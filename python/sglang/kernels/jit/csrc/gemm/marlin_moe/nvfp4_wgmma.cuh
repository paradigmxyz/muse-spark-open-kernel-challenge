// Grouped W4A16 GEMM over the existing Marlin NVFP4 payload.
// No persistent alternate weight layout or expanded-weight cache.
#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/utils.cuh>
#include <tvm/ffi/container/tensor.h>
#include <algorithm>
#include <cstdint>

namespace sglang::marlin_nvfp4_wgmma {
using bf16 = __nv_bfloat16;

__device__ __forceinline__ uint32_t duplicate_scale(uint8_t byte) {
  uint32_t bits = ((uint32_t(byte) & 128) << 7) | ((uint32_t(byte) & 127) << 4);
  return bits | (bits << 16);
}

__device__ __forceinline__ uint32_t decode_pair(uint32_t q, uint32_t scale) {
  uint32_t bits = ((q & 0x00070007u) << 6) | ((q & 0x00080008u) << 12);
  uint32_t result, minus_zero = 0x80008000u;
  asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(result) : "r"(bits), "r"(scale), "r"(minus_zero));
  return result;
}

__device__ __forceinline__ void load_fragment(
    uint32_t (&a)[4], const uint32_t* packed, const uint8_t* scales, int tile_n, int kt, int N) {
  int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  // Marlin stores the four warps' words interleaved within each K16/N64 tile.
  uint32_t word = packed[(int64_t(kt) * (N / 64) + tile_n) * 128 + lane * 4 + warp];
  int column = tile_n * 64 + (lane / 4) * 8 + (warp / 2) * 4 + warp % 2;
  uint32_t s0 = duplicate_scale(scales[int64_t(kt) * N + column]);
  uint32_t s1 = duplicate_scale(scales[int64_t(kt) * N + column + 2]);
  // WGMMA A fragment order: row0/K0, row8/K0, row0/K8, row8/K8.
  a[0] = decode_pair(word, s0);
  a[1] = decode_pair(word >> 8, s1);
  a[2] = decode_pair(word >> 4, s0);
  a[3] = decode_pair(word >> 12, s1);
}

template <int T>
__device__ __forceinline__ uint64_t descriptor(const bf16* ptr) {
  uint64_t start = (uint64_t(__cvta_generic_to_shared(ptr)) >> 4) & 0x3fffu;
  return start | (uint64_t(T * 16 / 16) << 16) | (uint64_t(128 / 16) << 32);
}

template <int T>
__device__ __forceinline__ void copy_activation(
    bf16* shared, const bf16* input, const int32_t* routes, int k_base, int K, int route_count, int topk) {
  for (int item = threadIdx.x; item < T * 8; item += 128) {
    int token = item / 8, k_group = item % 8;
    int route = routes[token];
    bool valid = route >= 0 && route < route_count;
    const bf16* source = input + int64_t(valid ? route / topk : 0) * K + k_base + k_group * 8;
    uint32_t target = uint32_t(__cvta_generic_to_shared(shared + k_group * T * 8 + token * 8));
    int bytes = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(target), "l"(source), "r"(bytes));
  }
  asm volatile("cp.async.commit_group;");
}

template <int T>
__device__ __forceinline__ void mma(float (&d)[T / 2], const uint32_t (&a)[4], const bf16* shared) {
#if __CUDA_ARCH__ >= 900
  uint64_t b = descriptor<T>(shared);
  if constexpr (T == 64) {
  asm volatile(
    "{ .reg .pred p; setp.ne.b32 p, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
    "{%32,%33,%34,%35}, %36, p, 1, 1, 0; }"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
      "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
      "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
      "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
  } else {
  asm volatile(
    "{ .reg .pred p; setp.ne.b32 p, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},{%64,%65,%66,%67}, %68, p, 1, 1, 0; }"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
      "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
      "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
      "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
      "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
      "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
      "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
      "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
  }
#else
  // SM80 implementation of the identical fragments and K16 accumulation.
  // This also allows real GPU validation of routing, decode and the epilogue.
  int lane = threadIdx.x % 32;
  #pragma unroll
  for (int tile = 0; tile < T / 8; ++tile) {
    int token = tile * 8 + lane / 4, kp = lane % 4 * 2;
    uint32_t b0 = *reinterpret_cast<const uint32_t*>(shared + token * 8 + kp);
    uint32_t b1 = *reinterpret_cast<const uint32_t*>(shared + T * 8 + token * 8 + kp);
    asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[tile * 4]), "+f"(d[tile * 4 + 1]), "+f"(d[tile * 4 + 2]), "+f"(d[tile * 4 + 3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
  }
#endif
}

template <int T>
__global__ __launch_bounds__(128) void grouped(
    const bf16* input, const uint32_t* packed, const uint8_t* scales, const bf16* gain,
    const int32_t* routes, const int32_t* experts, const int32_t* counts,
    bf16* output, int N, int K, int route_count, int topk) {
  __shared__ __align__(128) bf16 activation[2][T * 64];
  int prefix = counts[1];
  int active_blocks = counts[0] / T - prefix;
  int tasks = active_blocks * (N / 64);
  for (int task = blockIdx.x; task < tasks; task += gridDim.x) {
    int route_block = prefix + task / (N / 64);
    int expert = experts[route_block];
    if (expert < 0) continue;
    const int32_t* task_routes = routes + route_block * T;
    int tile_n = task % (N / 64);
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int row0 = tile_n * 64 + warp * 16 + lane / 4;
    const uint32_t* task_packed = packed + int64_t(expert) * N * K / 8;
    const uint8_t* task_scales = scales + int64_t(expert) * N * K / 16;
    float accum[T / 2] = {};
    uint32_t fragments[2][4][4];
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
      load_fragment(fragments[0][step], task_packed, task_scales, tile_n, step, N);
    }
    copy_activation<T>(activation[0], input, task_routes, 0, K, route_count, topk);
    asm volatile("cp.async.wait_group 0;");
    __syncthreads();
    for (int pair_base = 0; pair_base < K; pair_base += 128) {
      // Constant stage indices are essential: dynamic indexing moves the
      // two fragment banks into local memory instead of registers.
      #pragma unroll
      for (int stage = 0; stage < 2; ++stage) {
      int k_base = pair_base + stage * 64;
      if (k_base >= K) continue;
      if (k_base + 64 < K) {
        copy_activation<T>(activation[stage ^ 1], input, task_routes, k_base + 64, K, route_count, topk);
      }
      auto& a = fragments[stage];
#if __CUDA_ARCH__ >= 900
      // Compiler fences keep register producers before the WGMMA fence.
      #pragma unroll
      for (int step = 0; step < 4; ++step) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) asm volatile("" : "+r"(a[step][i]) :: "memory");
      }
      #pragma unroll
      for (int i = 0; i < T / 2; ++i) asm volatile("" : "+f"(accum[i]) :: "memory");
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#endif
      #pragma unroll
      for (int step = 0; step < 4; ++step) mma<T>(accum, a[step], activation[stage] + step * T * 16);
#if __CUDA_ARCH__ >= 900
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
#endif
      // Decode the NEXT register bank while the current WGMMA group runs.
      // The current A bank and accumulator remain untouched until wait 0.
      if (k_base + 64 < K) {
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
          load_fragment(fragments[stage ^ 1][step], task_packed, task_scales,
                        tile_n, (k_base + 64) / 16 + step, N);
        }
      }
#if __CUDA_ARCH__ >= 900
      asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
      #pragma unroll
      for (int step = 0; step < 4; ++step) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) asm volatile("" : "+r"(a[step][i]) :: "memory");
      }
      #pragma unroll
      for (int i = 0; i < T / 2; ++i) asm volatile("" : "+f"(accum[i]) :: "memory");
#endif
      asm volatile("cp.async.wait_group 0;");
      __syncthreads();
      }
    }
    bf16 global = gain[expert];
    #pragma unroll
    for (int i = 0; i < T / 2; ++i) {
      int n = row0 + (i % 4 / 2) * 8;
      int token = lane % 4 * 2 + i % 2 + i / 4 * 8;
      int route = task_routes[token];
      if (route >= 0 && route < route_count) {
        output[int64_t(route) * N + n] = __hmul(__float2bfloat16_rn(accum[i]), global);
      }
    }
    // All shared reads are complete before the next persistent task.
    __syncthreads();
  }
}
}  // namespace sglang::marlin_nvfp4_wgmma

namespace sglang {
template <int T>
struct MarlinNvfp4Wgmma {
  using TensorView = tvm::ffi::TensorView;
  static void run(TensorView input, TensorView weight, TensorView scales, TensorView gain,
                  TensorView routes, TensorView experts, TensorView counts, TensorView output, int topk, int sms) {
    using namespace host;
    using marlin_nvfp4_wgmma::bf16;
    CHECK_HOST(input.ndim() == 2 && output.ndim() == 2 && topk > 0);
    if (input.size(0) == 0) {
      CHECK_HOST(output.size(0) == 0);
      return;
    }
    auto M = SymbolicSize{"M"}, K = SymbolicSize{"K"}, N = SymbolicSize{"N"}, E = SymbolicSize{"E"};
    auto R = SymbolicSize{"R"}, B = SymbolicSize{"B"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({M, K}).with_dtype<bf16>().with_device(device).verify(input);
    TensorMatcher({M.unwrap() * topk, N}).with_dtype<bf16>().with_device(device).verify(output);
    TensorMatcher({E, K.unwrap() / 16, N.unwrap() * 2}).with_dtype<int32_t>().with_device(device).verify(weight);
    TensorMatcher({E, K.unwrap() / 16, N}).with_dtype<uint8_t>().with_device(device).verify(scales);
    TensorMatcher({E}).with_dtype<bf16>().with_device(device).verify(gain);
    TensorMatcher({R}).with_dtype<int32_t>().with_device(device).verify(routes);
    TensorMatcher({B}).with_dtype<int32_t>().with_device(device).verify(experts);
    TensorMatcher({2}).with_dtype<int32_t>().with_device(device).verify(counts);
    CHECK_HOST(topk > 0 && sms > 0 && N.unwrap() % 64 == 0 && K.unwrap() % 64 == 0);
    if (M.unwrap() == 0) return;
    int route_count = M.unwrap() * topk;
    int tasks = div_ceil(route_count + E.unwrap() * (T - 1), T) * (N.unwrap() / 64);
    int grid = std::min(tasks, sms * 4);
    LaunchKernel(grid, 128, device.unwrap())(
        marlin_nvfp4_wgmma::grouped<T>, static_cast<const bf16*>(input.data_ptr()),
        static_cast<const uint32_t*>(weight.data_ptr()), static_cast<const uint8_t*>(scales.data_ptr()),
        static_cast<const bf16*>(gain.data_ptr()), static_cast<const int32_t*>(routes.data_ptr()),
        static_cast<const int32_t*>(experts.data_ptr()), static_cast<const int32_t*>(counts.data_ptr()),
        static_cast<bf16*>(output.data_ptr()), int(N.unwrap()), int(K.unwrap()), route_count, topk);
  }
};
}  // namespace sglang
