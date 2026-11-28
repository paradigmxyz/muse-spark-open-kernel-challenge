#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

namespace sglang {

namespace device::marlin_routed {

constexpr int kTileBytes = 512, kScaleBytes = 64, kTileRows = 64;

struct Job {
  int expert, begin, count, pad;
};

struct RouteParams {
  const int* __restrict__ topk_ids;
  const int* __restrict__ expert_map;
  int* __restrict__ local_ids;
  int* __restrict__ zero;
  int* __restrict__ route_slots;
  Job* __restrict__ jobs;
  int* __restrict__ num_jobs;
  uint32_t num_slots, num_experts, num_global, num_zero;
  uint32_t num_owned;
  // [num_replicas, 3] (expert, holder, its slot) by holder, a slot's owners distinct, or null; per_rank experts a rank.
  // route1_kernel reads it before its PDL wait: its one writer is a route kernel's re-pick, and a layer's route
  // kernels are never PDL neighbours. A path that routes one layer twice in a row must read it after the wait.
  int* __restrict__ replicas;
  uint32_t num_replicas;
  int rank, per_rank;
  int64_t* __restrict__ adapt;
  uint32_t adapt_tensors;
};

SGL_DEVICE bool job_before(const RouteParams& p, uint32_t f, int cf, uint32_t e, int c) {
  if ((f < p.num_owned) != (e < p.num_owned)) return f < p.num_owned;
  return cf > c || (cf == c && f < e);
}

SGL_DEVICE int route_expert(const RouteParams& p, uint32_t i) {
  const int e = p.topk_ids[i];
  if (!p.expert_map) return e;
  return e >= 0 && uint32_t(e) < p.num_global ? p.expert_map[e] : -1;
}

enum : int { kRepExpert, kRepSlot, kRepOwner, kRepPrice, kRepSrc, kRepCols };
constexpr int kRepMaxSlots = 8;

constexpr int64_t kAdaptWarmCalls = 1024, kAdaptRoutes = 256;

template <int kThreads>
SGL_DEVICE void adapt_replicas(const RouteParams& p, int (*s_rep)[kRepCols], uint32_t world, uint32_t slots) {
  __shared__ int64_t s_phase;
  __shared__ int s_pick[32][8];
  const uint32_t tid = threadIdx.x;
  int64_t* state = p.adapt + p.num_global;
  if (tid == 0) {
    s_phase = 0;
    if (state[0] == 0 && ++state[1] >= kAdaptWarmCalls)
      s_phase = state[0] = 1;
    else if (state[0] == 1 && (state[2] += p.num_slots) >= kAdaptRoutes * p.num_global)
      s_phase = state[0] = 2;
  }
  __syncthreads();
  if (s_phase == 1)
    for (uint32_t g = tid; g < p.num_global; g += kThreads)
      p.adapt[g] = 0;
  if (s_phase != 2) return;
  for (uint32_t g = tid; g < p.num_global; g += kThreads) {
    const int64_t* c = p.adapt + g / p.per_rank * p.per_rank;
    const int e = g % p.per_rank;
    const int64_t ce = __ldcg(c + e);
    uint32_t rank = 0;
    for (int f = 0; f < p.per_rank; ++f) {
      const int64_t cf = __ldcg(c + f);
      rank += cf > ce || (cf == ce && f < e);
    }
    if (rank < slots) s_pick[g / p.per_rank][rank] = e;
  }
  __syncthreads();
  for (uint32_t k = tid; k < p.num_replicas; k += kThreads) {
    const int owner = s_rep[k][0] / p.per_rank;
    s_rep[k][0] = p.replicas[3 * k] = owner * p.per_rank + s_pick[owner][k % slots];
  }
  __syncthreads();
  uint8_t* const* ptr = reinterpret_cast<uint8_t* const*>(state + 3);
  const int64_t* bytes = state + 3 + world * p.adapt_tensors;
  for (uint32_t k = p.rank * slots; k < p.rank * slots + slots; ++k) {
    const int g = s_rep[k][0], owner = g / p.per_rank;
    for (uint32_t t = 0; t < p.adapt_tensors; ++t) {
      const int64_t n = bytes[t];
      const uint8_t* src = ptr[owner * p.adapt_tensors + t] + (g % p.per_rank) * n;
      uint8_t* dst = ptr[p.rank * p.adapt_tensors + t] + s_rep[k][kRepSlot] * n;
      if (n % 16 == 0) {
        for (int64_t i = tid; i < n / 16; i += kThreads)
          reinterpret_cast<uint4*>(dst)[i] = __ldcg(reinterpret_cast<const uint4*>(src) + i);
      } else {
        for (int64_t i = tid; i < n; i += kThreads)
          dst[i] = src[i];
      }
    }
  }
  __syncthreads();
}

SGL_DEVICE uint32_t smem_u32(const void* ptr) {
  return uint32_t(__cvta_generic_to_shared(ptr));
}

SGL_DEVICE void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(smem_u32(bar)), "r"(count));
}

SGL_DEVICE void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared.b64 _, [%0];" ::"r"(smem_u32(bar)) : "memory");
}

SGL_DEVICE void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n\t.reg .pred p;\n\t"
      "WAIT_%=: mbarrier.try_wait.parity.shared.b64 p, [%0], %1;\n\t"
      "@!p bra WAIT_%=;\n\t}\n" ::"r"(smem_u32(bar)),
      "r"(parity)
      : "memory");
}

SGL_DEVICE int ld_acquire_gpu(const int* ptr) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
  return v;
}

SGL_DEVICE void cp_async16(void* smem, const void* gmem) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(smem_u32(smem)), "l"(gmem) : "memory");
}

SGL_DEVICE void cp_async_arrive(uint64_t* bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" ::"r"(smem_u32(bar)) : "memory");
}

// Bulk copies (async proxy) refill the slot after this release: fence this thread's generic-proxy reads first.
SGL_DEVICE void release_slot(uint64_t* bar, int lane) {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncwarp();
  if (lane == 0) mbar_arrive(bar);
}

SGL_DEVICE void mbar_arrive_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
}

SGL_DEVICE void bulk_copy_g2s(void* smem, const void* gmem, uint32_t bytes, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(smem_u32(smem)),
      "l"(gmem),
      "r"(bytes),
      "r"(smem_u32(bar))
      : "memory");
}

SGL_DEVICE void bulk_copy_ef(void* smem, const void* gmem, uint32_t bytes, uint64_t* bar) {
  uint64_t p;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
      :
      : "r"(smem_u32(smem)), "l"(gmem), "r"(bytes), "r"(smem_u32(bar)), "l"(p)
      : "memory");
}

SGL_DEVICE float silu_mul(float g, float u) {
  float t, e, d, r;
  asm("mul.ftz.f32 %0, %1, 0fBFB8AA3B;" : "=f"(t) : "f"(g));
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(t));
  asm("add.ftz.f32 %0, %1, 0f3F800000;" : "=f"(d) : "f"(e));
  asm("div.approx.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(g), "f"(d));
  asm("mul.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(r), "f"(u));
  return r;
}

SGL_DEVICE void dequant_scale_pairs(uint32_t q, bf16x2_t* pairs) {
  uint32_t odd, lo, hi;
  asm("prmt.b32 %0, %1, 0, 0x4341;" : "=r"(odd) : "r"(q));
  asm("mad.lo.u32 %0, %1, 16, 0x38003800;" : "=r"(lo) : "r"(q & 0x00FF00FFu));
  asm("mad.lo.u32 %0, %1, 16, 0x38003800;" : "=r"(hi) : "r"(odd));
  pairs[0] = *reinterpret_cast<const bf16x2_t*>(&lo);
  pairs[1] = *reinterpret_cast<const bf16x2_t*>(&hi);
}

SGL_DEVICE void make_a_fragment(uint32_t w, bf16x2_t scale, uint32_t (&a)[4]) {
  constexpr uint32_t m = 0x81C081C0u;
  const uint32_t r[4] = {w & m, __funnelshift_r(w, w, 4) & m, (w << 6) & m, ((w << 2) ^ (w >> 6)) & m};
  const bf16x2_t sx = __bfloat162bfloat162(scale.x), sy = __bfloat162bfloat162(scale.y);
  const bf16x2_t* b = reinterpret_cast<const bf16x2_t*>(r);
  const bf16x2_t v[4] = {__hmul2(b[0], sx), __hmul2(b[1], sy), __hmul2(b[2], sx), __hmul2(b[3], sy)};
  for (int i = 0; i < 4; ++i)
    a[i] = *reinterpret_cast<const uint32_t*>(&v[i]);
}

SGL_DEVICE int acc_row(int lane, int c) {
  return lane / 4 + (c >= 2 ? 8 : 0);
}
SGL_DEVICE int acc_token(int lane, int q, int c) {
  return q * 8 + (lane % 4) * 2 + (c & 1);
}

template <int kThreads, class F>
SGL_DEVICE void for_chunk(const RouteParams& p, F&& f) {
  const uint32_t per = (p.num_slots + gridDim.x - 1) / gridDim.x, begin = min(p.num_slots, blockIdx.x * per),
                 end = min(p.num_slots, begin + per);
  for (uint32_t i = begin + threadIdx.x; i < end; i += kThreads)
    f(i);
}

template <int kThreads, int kMaxExperts, int kMaxRoutes, typename... Counts>
__global__ void __launch_bounds__(kThreads)
    route_kernel(const RouteParams p, const Counts* __restrict__... cta_counts) {
  __shared__ int s_count[kMaxExperts], s_fill[kMaxExperts], s_offset[kMaxExperts], s_job_base[kMaxExperts];
  const uint32_t tid = threadIdx.x;
  for (uint32_t e = tid; e < p.num_experts; e += kThreads) {
    s_count[e] = 0;
    s_fill[e] = 0;
  }
  __syncthreads();
  const uint32_t num_counts = gridDim.x * p.num_experts;
  for (uint32_t j = tid; j < num_counts; j += kThreads) {
    const int n = (cta_counts[j], ...);
    const uint32_t e = j % p.num_experts;
    if (n != 0) {
      atomicAdd(&s_count[e], n);
      if (j / p.num_experts < blockIdx.x) atomicAdd(&s_fill[e], n);
    }
  }
  __syncthreads();
  for (uint32_t e = tid; e < p.num_experts; e += kThreads) {
    const int c = s_count[e];
    int offset = 0, job_base = 0;
    for (uint32_t f = 0; f < p.num_experts; ++f) {
      const int cf = s_count[f];
      if (f < e) offset += cf;
      if (job_before(p, f, cf, e, c)) job_base += (cf + kMaxRoutes - 1) / kMaxRoutes;
    }
    s_offset[e] = offset;
    s_job_base[e] = job_base;
    s_fill[e] += offset;
  }
  __syncthreads();
  for_chunk<kThreads>(p, [&](uint32_t i) {
    const int e = p.expert_map ? p.local_ids[i] : route_expert(p, i);
    if (e >= 0) p.route_slots[atomicAdd(&s_fill[e], 1)] = int(i);
  });
  if (blockIdx.x != 0) return;
  for (uint32_t j = tid; j < p.num_zero; j += kThreads)
    p.zero[j] = 0;
  for (uint32_t e = tid; e < p.num_experts; e += kThreads) {
    const int c = s_count[e];
    for (int j = 0; j * kMaxRoutes < c; ++j) {
      const int begin = j * kMaxRoutes;
      p.jobs[s_job_base[e] + j] = Job{int(e), s_offset[e] + begin, min(kMaxRoutes, c - begin), 0};
    }
  }
  if (tid == 0) {
    int total = 0;
    for (uint32_t f = 0; f < p.num_experts; ++f)
      total += (s_count[f] + kMaxRoutes - 1) / kMaxRoutes;
    *p.num_jobs = total;
  }
}

template <int kThreads, int kMaxRoutes, int kPer>
__global__ void __launch_bounds__(kThreads, 2) route1_kernel(const RouteParams p) {
  extern __shared__ int s_tables[];
  __shared__ int s_load[32];
  __shared__ int64_t s_adapt_phase;
  const bool plan = p.replicas != nullptr;
  const uint32_t o_map = p.num_experts, o_rep = o_map + (plan ? p.num_global : 0);
  const uint32_t o_offset = o_rep + (plan ? kRepCols * (p.num_replicas + 1) : 0);
#define s_count (s_tables)
#define s_map (s_tables + o_map)
#define s_rep (reinterpret_cast<int (*)[kRepCols]>(s_tables + o_rep))
#define s_offset (s_tables + o_offset)
#define for_slots(j, i)                                                                              \
  _Pragma("unroll") for (int j = 0; j < kPer; ++j) if (uint32_t(j) * kThreads >= p.num_slots) break; \
  else if (const uint32_t i = tid + j * kThreads; i < p.num_slots)
  constexpr uint32_t kWarps = kThreads / 32;
  const uint32_t tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
  const uint32_t side = kThreads - 1 - tid;
  const uint32_t world = plan ? p.num_global / p.per_rank : 1, slots = plan ? p.num_replicas / world : 0;
  auto cost = [](uint32_t c) { return int(4 * ((c + kMaxRoutes - 1) / kMaxRoutes) + (c + 7) / 8); };
  for (uint32_t e = tid; e < p.num_experts; e += kThreads)
    s_count[e] = 0;
  if (plan) {  // the expert map: a load-time table no kernel writes, so it loads before the PDL wait
    for (uint32_t g = tid; g < p.num_global; g += kThreads) {
      s_map[g] = p.expert_map[g];
      s_offset[g] = 0;
    }
    if (tid < kRepCols) s_rep[p.num_replicas][tid] = 0;
    for (uint32_t k = side; k < p.num_replicas; k += kThreads) {
      const int g = p.replicas[3 * k];
      const uint32_t owner = uint32_t(g) / uint32_t(p.per_rank);
      s_rep[k][kRepExpert] = g;
      s_rep[k][kRepSlot] = p.replicas[3 * k + 2];
      s_rep[k][kRepOwner] = int(owner);
      if (owner < world) s_rep[owner * slots + k % slots][kRepSrc] = int(k / slots);
    }
  }
  __syncthreads();
  PDLWaitPrimary<true>();
  PDLTriggerSecondary<true>();
  int ex[kPer];
#pragma unroll
  for (int j = 0; j < kPer; ++j)
    ex[j] = -1;
  for_slots(j, i) ex[j] = p.topk_ids[i];
  for (uint32_t j = side; j < p.num_zero; j += kThreads)
    p.zero[j] = 0;
  if (plan) {
    if (tid == 0) s_adapt_phase = p.adapt ? p.adapt[p.num_global] : 2;
    for_slots(j, i) {
      if (uint32_t(ex[j]) < p.num_global) atomicAdd(&s_offset[ex[j]], 1);
    }
    __syncthreads();
    if (s_adapt_phase != 2) {
      if (s_adapt_phase == 1) {
        for (uint32_t g = tid; g < p.num_global; g += kThreads)
          if (s_offset[g] > 0) atomicAdd(reinterpret_cast<unsigned long long*>(p.adapt) + g, s_offset[g]);
        __syncthreads();
      }
      adapt_replicas<kThreads>(p, s_rep, world, slots);
    }
    for (uint32_t r = warp; r < world; r += kWarps) {
      int load = 0;
      for (uint32_t e = lane; e < uint32_t(p.per_rank); e += 32)
        load += cost(s_offset[r * p.per_rank + e]);
      load = __reduce_add_sync(~0u, load);
      if (lane == 0) s_load[r] = load;
    }
    for (uint32_t k = side; k < p.num_replicas; k += kThreads)
      s_rep[k][kRepPrice] = cost(s_offset[s_rep[k][kRepExpert]]);
    for (uint32_t g = side; g < p.num_global; g += kThreads)
      if (s_map[g] >= 0) s_count[s_map[g]] = s_offset[g];
    __syncthreads();
    if (warp == 0) {
      int owner[kRepMaxSlots], src[kRepMaxSlots], price[kRepMaxSlots], mine[kRepMaxSlots];
#pragma unroll
      for (int j = 0; j < kRepMaxSlots; ++j) {
        const int* row = s_rep[lane < world && uint32_t(j) < slots ? lane * slots + j : p.num_replicas];
        owner[j] = row[kRepOwner], src[j] = row[kRepSrc], price[j] = row[kRepPrice];
        mine[j] = __shfl_sync(~0u, price[j], src[j]);
      }
      int load = lane < world ? s_load[lane] : 0;
      uint32_t taken = 0;
      for (int sweep = 0; sweep < 2; ++sweep) {
#pragma unroll
        for (int j = 0; j < kRepMaxSlots; ++j) {
          if (uint32_t(j) >= slots) break;
          const int owner_load = __shfl_sync(~0u, load, owner[j]), src_load = __shfl_sync(~0u, load, src[j]);
          const int give = (taken >> j & 1) == 0 && load + price[j] < owner_load ? price[j] : 0;
          const int lend = src_load < load - mine[j] ? mine[j] : 0;
          load += give - lend, mine[j] -= lend;
          taken |= uint32_t(give != 0) << j;
        }
      }
      const int* row = s_rep[lane < slots ? p.rank * slots + lane : p.num_replicas];
      const uint32_t took = __shfl_sync(~0u, taken, p.rank), gave = __shfl_sync(~0u, taken, row[kRepSrc]);
      if (gave >> lane & 1) {
        const int g = s_rep[row[kRepSrc] * slots + lane][kRepExpert];
        if (s_map[g] >= 0) s_count[s_map[g]] = 0;
        s_map[g] = -1;
      }
      if (took >> lane & 1) {
        const int g = row[kRepExpert];
        s_map[g] = row[kRepSlot];
        s_count[row[kRepSlot]] = s_offset[g];
      }
    }
    __syncthreads();
    for_slots(j, i) {
      ex[j] = uint32_t(ex[j]) < p.num_global ? s_map[ex[j]] : -1;
      p.local_ids[i] = ex[j];
    }
  } else {
    if (const int* map = p.expert_map) {
      for_slots(j, i) {
        ex[j] = uint32_t(ex[j]) < p.num_global ? map[ex[j]] : -1;
        p.local_ids[i] = ex[j];
      }
    }
    for_slots(j, i) {
      if (ex[j] >= 0) atomicAdd(&s_count[ex[j]], 1);
    }
    __syncthreads();
  }
  for (uint32_t e = side; e < p.num_experts; e += kThreads) {
    const int c = s_count[e];
    int offset = 0, job_base = 0, total = 0;
    for (uint32_t f = 0; f < p.num_experts; ++f) {
      const int cf = s_count[f], jobs = int(uint32_t(cf + kMaxRoutes - 1) / kMaxRoutes);
      offset += f < e ? cf : 0;
      job_base += job_before(p, f, cf, e, c) ? jobs : 0;
      total += jobs;
    }
    s_offset[e] = offset;
    for (int j = 0; j * kMaxRoutes < c; ++j)
      p.jobs[job_base + j] = Job{int(e), offset + j * kMaxRoutes, min(kMaxRoutes, c - j * kMaxRoutes), 0};
    if (e == 0) *p.num_jobs = total;
  }
  __syncthreads();
  for_slots(j, i) {
    if (ex[j] >= 0) p.route_slots[atomicAdd(&s_offset[ex[j]], 1)] = int(i);
  }
#undef for_slots
#undef s_count
#undef s_map
#undef s_rep
#undef s_offset
}

template <int kThreads, int kMaxExperts>
__global__ void __launch_bounds__(kThreads) route_count_kernel(const RouteParams p, int* __restrict__ cta_counts) {
  constexpr int kWarps = kThreads / 32;
  __shared__ int s_count[kWarps][kMaxExperts];
  const uint32_t tid = threadIdx.x, warp = tid / 32;
  for (uint32_t j = tid; j < kWarps * p.num_experts; j += kThreads)
    s_count[j / p.num_experts][j % p.num_experts] = 0;
  __syncthreads();
  for_chunk<kThreads>(p, [&](uint32_t i) {
    const int e = route_expert(p, i);
    if (p.expert_map) p.local_ids[i] = e;
    if (e >= 0) atomicAdd(&s_count[warp][e], 1);
  });
  __syncthreads();
  for (uint32_t e = tid; e < p.num_experts; e += kThreads) {
    int c = 0;
#pragma unroll
    for (int w = 0; w < kWarps; ++w)
      c += s_count[w][e];
    cta_counts[size_t(blockIdx.x) * p.num_experts + e] = c;
  }
}

}  // namespace device::marlin_routed

namespace host::marlin_routed {

using namespace device::marlin_routed;
using tvm::ffi::Optional;
using TV = tvm::ffi::TensorView;

constexpr int kRouteThreads = 512, kRouteMaxExperts = 1024, kRoutePassThreads = 256, kRouteOneCtaSlots = 4096;

template <typename T>
void verify_cuda(std::initializer_list<details::SizeRef> shape, SymbolicDevice& device, TV t, DebugInfo info = {}) {
  TensorMatcher(shape).with_device<kDLCUDA>(device).with_dtype<T>().verify(t, info);
}

template <typename T>
T* ptr(TV t) {
  return static_cast<T*>(t.data_ptr());
}

inline void verify_experts(SymbolicSize& num, int64_t k, int64_t n, SymbolicDevice& device, TV w, TV s, TV g) {
  verify_cuda<int>({num, k / 16, n * 2}, device, w);
  verify_cuda<fp8_e4m3_t>({num, k / 16, n}, device, s);
  verify_cuda<bf16_t>({num}, device, g);
}

template <int kMaxRoutes>
void route(
    TV topk_ids,
    TV route_slots,
    TV jobs,
    TV num_jobs,
    int64_t num_experts,
    Optional<TV> expert_map,
    Optional<TV> local_ids,
    Optional<TV> zero,
    Optional<TV> cta_counts,
    int64_t num_owned,
    Optional<TV> replicas,
    int64_t rank,
    Optional<TV> adapt) {
  SymbolicSize S{"slots"}, J{"jobs"}, G{"num_global"}, Z{"num_zero"}, C{"cta_counts"};
  SymbolicDevice device;
  device.set_options<kDLCUDA>();
  verify_cuda<int>({S}, device, topk_ids);
  verify_cuda<int>({S}, device, route_slots);
  verify_cuda<int>({J, 4}, device, jobs);
  verify_cuda<int>({1}, device, num_jobs);
  CHECK_HOST(num_experts > 0 && num_experts <= kRouteMaxExperts) << "num_experts " << num_experts;
  const int64_t num_slots = S.unwrap();
  CHECK_HOST(J.unwrap() >= num_experts + num_slots / kMaxRoutes) << "jobs " << J.unwrap();
  CHECK_HOST(expert_map.has_value() == local_ids.has_value()) << "expert_map / local_ids";
  auto opt = [&](Optional<TV> t, SymbolicSize& n) -> int* {
    if (!t.has_value()) return nullptr;
    verify_cuda<int>({n}, device, t.value());
    return ptr<int>(t.value());
  };
  RouteParams params{
      ptr<const int>(topk_ids),
      opt(expert_map, G),
      opt(local_ids, S),
      opt(zero, Z),
      ptr<int>(route_slots),
      ptr<Job>(jobs),
      ptr<int>(num_jobs),
      uint32_t(num_slots),
      uint32_t(num_experts),
      uint32_t(expert_map.has_value() ? G.unwrap() : 0),
      uint32_t(zero.has_value() ? Z.unwrap() : 0),
      uint32_t(num_owned)};
  CHECK_HOST(replicas.has_value() || !adapt.has_value()) << "adapt";
  if (replicas.has_value()) {
    SymbolicSize R{"replicas"};
    verify_cuda<int>({R, 3}, device, replicas.value());
    const int64_t num_global = params.num_global, num_replicas = R.unwrap();
    const int64_t world = (num_global + num_replicas) / num_experts, per_rank = world > 1 ? num_global / world : 0;
    CHECK_HOST(
        params.expert_map && world > 1 && world <= 32 && per_rank > 0 && world * per_rank == num_global &&
        per_rank < num_experts && world * (num_experts - per_rank) == num_replicas && num_replicas <= num_global &&
        num_global <= kRouteMaxExperts && num_replicas <= world * kRepMaxSlots && rank >= 0 && rank < world)
        << "replica layout";
    params.replicas = ptr<int>(replicas.value());
    params.num_replicas = uint32_t(num_replicas);
    params.rank = int(rank);
    params.per_rank = int(per_rank);
    if (adapt.has_value()) {
      SymbolicSize A{"adapt"};
      verify_cuda<int64_t>({A}, device, adapt.value());
      const int64_t tensors = (A.unwrap() - num_global - 3) / (world + 1);
      CHECK_HOST(tensors > 0 && A.unwrap() == num_global + 3 + (world + 1) * tensors) << "adapt layout";
      params.adapt = ptr<int64_t>(adapt.value());
      params.adapt_tensors = static_cast<uint32_t>(tensors);
    }
  }
  if (cta_counts.has_value()) {
    CHECK_HOST(!replicas.has_value()) << "replicas";
    auto* counts = opt(cta_counts, C);
    const int64_t grid = C.unwrap() / num_experts;
    CHECK_HOST(grid > 0 && grid * num_experts == C.unwrap()) << "cta_counts";
    LaunchKernel(uint32_t(grid), kRoutePassThreads, device.unwrap())(
        route_count_kernel<kRoutePassThreads, kRouteMaxExperts>, params, counts);
    route_kernel<kRoutePassThreads, kRouteMaxExperts, kMaxRoutes>
        <<<uint32_t(grid), kRoutePassThreads, 0, LaunchKernel::resolve_device(device.unwrap())>>>(
            params, static_cast<const int*>(counts));
    RuntimeDeviceCheck();
    return;
  }
  CHECK_HOST(num_slots <= kRouteOneCtaSlots) << "route " << num_slots << " slots";
  const int64_t mapped = replicas.has_value() ? params.num_global : 0;
  const int64_t rows = replicas.has_value() ? kRepCols * (params.num_replicas + 1) : 0;
  const size_t tables = sizeof(int) * (num_experts + mapped + rows + std::max(num_experts, mapped));
  LaunchKernel(1, kRouteThreads, device.unwrap(), tables)
      .enable_pdl(true)(route1_kernel<kRouteThreads, kMaxRoutes, kRouteOneCtaSlots / kRouteThreads>, params);
}

}  // namespace host::marlin_routed

}  // namespace sglang
