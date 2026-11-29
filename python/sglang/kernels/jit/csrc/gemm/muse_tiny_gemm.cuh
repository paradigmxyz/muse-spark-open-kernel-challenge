// Adapted from NVIDIA TensorRT-LLM cpp/tensorrt_llm/kernels/tinygemm2 (Apache-2.0): skinny-M BF16 GEMM,
// one 16-row weight tile x 8-token tile per CTA, TMA ring fed by 8 producer warps, 4 mma.sync consumer warps.
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cuda.h>
#include <cuda/barrier>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace sglang {

namespace muse_tiny_gemm {

using barrier = cuda::barrier<cuda::thread_scope_block>;

constexpr int kTileM = 16;
constexpr int kTileN = 8;
constexpr int kTileK = 64;
constexpr int kUnroll = 4;
constexpr int kThreads = 384;

__device__ __forceinline__ void ldmatrix2(__nv_bfloat16 rv[4], uint32_t smem_ptr) {
  int x, y;
  asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0, %1}, [%2];\n" : "=r"(x), "=r"(y) : "r"(smem_ptr));
  int* rvi = reinterpret_cast<int*>(&rv[0]);
  rvi[0] = x;
  rvi[1] = y;
}

__device__ __forceinline__ void ldmatrix4(__nv_bfloat16 rv[8], uint32_t smem_ptr) {
  int x, y, z, w;
  asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(x), "=r"(y), "=r"(z), "=r"(w)
               : "r"(smem_ptr));
  int* rvi = reinterpret_cast<int*>(&rv[0]);
  rvi[0] = x;
  rvi[1] = y;
  rvi[2] = z;
  rvi[3] = w;
}

__device__ __forceinline__ void hmma16816(float d[4], __nv_bfloat16 a[8], __nv_bfloat16 b[4], float c[4]) {
  const uint32_t* A = reinterpret_cast<const uint32_t*>(&a[0]);
  const uint32_t* B = reinterpret_cast<const uint32_t*>(&b[0]);
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(A[0]), "r"(A[1]), "r"(A[2]), "r"(A[3]), "r"(B[0]), "r"(B[1]), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

__device__ __forceinline__ void bar_wait(uint32_t bar_ptr, int phase) {
  asm volatile(
      "{\n"
      ".reg .pred P1;\n"
      "LAB_WAIT:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
      "@P1 bra.uni DONE;\n"
      "bra.uni LAB_WAIT;\n"
      "DONE:\n"
      "}\n" ::"r"(bar_ptr),
      "r"(phase));
}

__device__ __forceinline__ bool bar_try_wait(uint32_t bar_ptr, int phase) {
  uint32_t success;
  asm volatile(
      "{\n\t"
      ".reg .pred P1; \n\t"
      "mbarrier.try_wait.parity.shared::cta.b64 P1, [%1], %2; \n\t"
      "selp.b32 %0, 1, 0, P1; \n\t"
      "}"
      : "=r"(success)
      : "r"(bar_ptr), "r"(phase));
  return success;
}

__device__ __forceinline__ uint32_t elect_one_sync() {
  uint32_t pred = 0;
  uint32_t laneid = 0;
  asm volatile(
      "{\n"
      ".reg .b32 %%rx;\n"
      ".reg .pred %%px;\n"
      "     elect.sync %%rx|%%px, %2;\n"
      "@%%px mov.s32 %1, 1;\n"
      "     mov.s32 %0, %%rx;\n"
      "}\n"
      : "+r"(laneid), "+r"(pred)
      : "r"(0xFFFFFFFF));
  return pred;
}

// output [tokens, rows] = activations [tokens, K] x weights [rows, K]^T; M = weight rows, N = tokens.
template <int STAGES, bool INTERLEAVE>
__global__ __launch_bounds__(kThreads, 1) void tiny_gemm_kernel(
    __nv_bfloat16* output,
    int M,
    int N,
    int K,
    const __grid_constant__ CUtensorMap weight_map,
    const __grid_constant__ CUtensorMap activation_map) {
  extern __shared__ __align__(128) char smem[];
  __nv_bfloat16* sh_weights = reinterpret_cast<__nv_bfloat16*>(&smem[0]);
  __nv_bfloat16* sh_activations = reinterpret_cast<__nv_bfloat16*>(
      &smem[STAGES * kUnroll * kTileM * kTileK * sizeof(__nv_bfloat16)]);
#pragma nv_diag_suppress static_var_with_dynamic_init
  __shared__ barrier bar_wt_ready[STAGES];
  __shared__ barrier bar_act_ready[STAGES];
  __shared__ barrier bar_data_consumed[STAGES];
  __shared__ float4 reduction_buffer[128];

  if (threadIdx.x == 0) {
    for (int i = 0; i < STAGES; i++) {
      init(&bar_wt_ready[i], 1);
      init(&bar_act_ready[i], 1);
      init(&bar_data_consumed[i], 32);
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    asm volatile("prefetch.tensormap [%0];" : : "l"(reinterpret_cast<uint64_t>(&weight_map)) : "memory");
    asm volatile("prefetch.tensormap [%0];" : : "l"(reinterpret_cast<uint64_t>(&activation_map)) : "memory");
  }
  __syncthreads();

  const int warp_id = threadIdx.x / 32;
  const int lane_id = threadIdx.x % 32;
  int phase = 0;
  const int mib = (INTERLEAVE ? blockIdx.y : blockIdx.x) * kTileM;
  const int ni = (INTERLEAVE ? blockIdx.x : blockIdx.y) * kTileN;
  float accum[4] = {0.f, 0.f, 0.f, 0.f};
  const int k_loops = (K + 4 * kTileK * kUnroll - 1) / (4 * (kTileK * kUnroll));

  if (warp_id >= 4 && elect_one_sync()) {
    int stage = warp_id % 4;
    const bool weight_warp = warp_id < 8;
    for (int ki = 0; ki < k_loops; ki++) {
      const int k = (ki * 4 + (warp_id % 4)) * kTileK * kUnroll;
      const uint64_t desc_wt = reinterpret_cast<uint64_t>(&weight_map);
      const uint64_t desc_act = reinterpret_cast<uint64_t>(&activation_map);
      const uint32_t bar_wt = __cvta_generic_to_shared(&bar_wt_ready[stage]);
      const uint32_t bar_act = __cvta_generic_to_shared(&bar_act_ready[stage]);
      const int bytes_wt = kTileM * kTileK * sizeof(__nv_bfloat16);
      const int bytes_act = kTileN * kTileK * sizeof(__nv_bfloat16);
      bar_wait(__cvta_generic_to_shared(&bar_data_consumed[stage]), phase ^ 1);
      if (weight_warp)
        asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" : : "r"(bar_wt), "r"(kUnroll * bytes_wt));
      else
        asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" : : "r"(bar_act), "r"(kUnroll * bytes_act));
      for (int i = 0; i < kUnroll; i++) {
        const uint32_t crd0 = k + i * kTileK;
        if (weight_warp) {
          const uint32_t dst = __cvta_generic_to_shared(&sh_weights[(stage * kUnroll + i) * kTileM * kTileK]);
          asm volatile(
              "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3,%4}], [%2];"
              :
              : "r"(dst), "l"(desc_wt), "r"(bar_wt), "r"(crd0), "r"(mib)
              : "memory");
        } else {
          const uint32_t dst = __cvta_generic_to_shared(&sh_activations[(stage * kUnroll + i) * kTileN * kTileK]);
          asm volatile(
              "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3,%4}], [%2];"
              :
              : "r"(dst), "l"(desc_act), "r"(bar_act), "r"(crd0), "r"(ni)
              : "memory");
        }
      }
      stage += 4;
      if (stage >= STAGES) {
        stage = warp_id % 4;
        phase ^= 1;
      }
    }
    // Drain: every issued stage must be consumed before the producer exits.
    for (int i = 0; i < (STAGES / 4) - 1; i++) {
      bar_wait(__cvta_generic_to_shared(&bar_data_consumed[stage]), phase ^ 1);
      stage += 4;
      if (stage >= STAGES) {
        stage = warp_id % 4;
        phase ^= 1;
      }
    }
  } else if (warp_id < 4) {
    int stage = warp_id;
    int cphase = 0;
    const int lane_div8 = lane_id / 8;
    const int lane_mod8 = lane_id % 8;
    const int row_wt = lane_mod8 + ((lane_div8 % 2) ? 8 : 0);
    const int col_off_wt = (lane_div8 / 2) ? 1 : 0;
    const int row_act = lane_mod8;
    const int row_offset = (reinterpret_cast<uintptr_t>(sh_weights) / 128) % 8;
    bool weight_ready = bar_try_wait(__cvta_generic_to_shared(&bar_wt_ready[stage]), cphase);
    bool act_ready = bar_try_wait(__cvta_generic_to_shared(&bar_act_ready[stage]), cphase);
#pragma unroll 2
    for (int ki = 0; ki < k_loops; ki++) {
      int next_stage = stage + 4;
      int next_phase = cphase;
      if (next_stage >= STAGES) {
        next_stage = warp_id;
        next_phase ^= 1;
      }
      while (!weight_ready || !act_ready) {
        weight_ready = bar_try_wait(__cvta_generic_to_shared(&bar_wt_ready[stage]), cphase);
        act_ready = bar_try_wait(__cvta_generic_to_shared(&bar_act_ready[stage]), cphase);
      }
      if (ki + 1 < k_loops) {
        weight_ready = bar_try_wait(__cvta_generic_to_shared(&bar_wt_ready[next_stage]), next_phase);
        act_ready = bar_try_wait(__cvta_generic_to_shared(&bar_act_ready[next_stage]), next_phase);
      }
#pragma unroll
      for (int su = 0; su < kUnroll; su++) {
        __nv_bfloat16* ptr_w = &sh_weights[(stage * kUnroll + su) * kTileM * kTileK];
        __nv_bfloat16* ptr_a = &sh_activations[(stage * kUnroll + su) * kTileN * kTileK];
#pragma unroll
        for (int kii = 0; kii < kTileK / 16; kii++) {
          __nv_bfloat16 a[8];
          __nv_bfloat16 b[4];
          int col = 2 * kii + col_off_wt;
          int col_sw = ((row_wt + row_offset) % 8) ^ col;
          ldmatrix4(a, __cvta_generic_to_shared(&ptr_w[row_wt * kTileK + col_sw * 8]));
          col = 2 * kii + lane_div8;
          col_sw = ((row_act + row_offset) % 8) ^ col;
          ldmatrix2(b, __cvta_generic_to_shared(&ptr_a[row_act * kTileK + 8 * col_sw]));
          hmma16816(accum, a, b, accum);
        }
      }
      asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];"
                   :
                   : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&bar_data_consumed[stage]))));
      stage = next_stage;
      cphase = next_phase;
    }
    reduction_buffer[threadIdx.x] = make_float4(accum[0], accum[1], accum[2], accum[3]);
    // Only the 128 consumer threads reach here; named barrier 1 keeps the producers out of it.
    asm volatile("bar.sync 1, 128;" ::: "memory");
    if (warp_id == 0) {
      const int tm = mib + lane_id / 4;
      const int tn = ni + 2 * (lane_id % 4);
      const float4 a1 = reduction_buffer[32 + threadIdx.x];
      const float4 a2 = reduction_buffer[64 + threadIdx.x];
      const float4 a3 = reduction_buffer[96 + threadIdx.x];
      accum[0] = accum[0] + a1.x + a2.x + a3.x;
      accum[1] = accum[1] + a1.y + a2.y + a3.y;
      accum[2] = accum[2] + a1.z + a2.z + a3.z;
      accum[3] = accum[3] + a1.w + a2.w + a3.w;
      if (tn < N && tm < M) output[tn * M + tm] = __float2bfloat16(accum[0]);
      if (tn + 1 < N && tm < M) output[(tn + 1) * M + tm] = __float2bfloat16(accum[1]);
      if (tn < N && tm + 8 < M) output[tn * M + tm + 8] = __float2bfloat16(accum[2]);
      if (tn + 1 < N && tm + 8 < M) output[(tn + 1) * M + tm + 8] = __float2bfloat16(accum[3]);
    }
  }
}

inline CUtensorMap make_map(const void* base, uint64_t cols, uint64_t rows, uint32_t box_rows) {
  CUtensorMap map{};
  uint64_t dim[2] = {cols, rows};
  uint64_t stride[1] = {cols * sizeof(__nv_bfloat16)};
  uint32_t box[2] = {kTileK, box_rows};
  uint32_t elem_stride[2] = {1, 1};
  const CUresult rc = cuTensorMapEncodeTiled(
      &map,
      CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
      2,
      const_cast<void*>(base),
      dim,
      stride,
      box,
      elem_stride,
      CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_128B,
      CU_TENSOR_MAP_L2_PROMOTION_NONE,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  ::sglang::host::RuntimeCheck(rc == CUDA_SUCCESS, "muse_tiny_gemm: tensor map encode failed ", static_cast<int>(rc));
  return map;
}

}  // namespace muse_tiny_gemm

template <int STAGES, bool INTERLEAVE>
inline void muse_tiny_gemm_run(tvm::ffi::TensorView x, tvm::ffi::TensorView w, tvm::ffi::TensorView out) {
  using namespace host;
  using namespace muse_tiny_gemm;
  SymbolicSize M{"tokens"}, N{"rows"}, K{"k"};
  SymbolicDevice device;
  device.set_options<kDLCUDA>();
  TensorMatcher({M, K}).with_dtype<bf16_t>().with_device<kDLCUDA>(device).ensure_alignment(16).verify(x);
  TensorMatcher({N, K}).with_dtype<bf16_t>().with_device<kDLCUDA>(device).ensure_alignment(16).verify(w);
  TensorMatcher({M, N}).with_dtype<bf16_t>().with_device<kDLCUDA>(device).verify(out);
  const int m = static_cast<int>(M.unwrap()), n = static_cast<int>(N.unwrap()), k = static_cast<int>(K.unwrap());
  RuntimeCheck(k % kTileK == 0, "muse_tiny_gemm: K must be a multiple of ", kTileK);
  const CUtensorMap wmap = make_map(w.data_ptr(), k, n, kTileM);
  const CUtensorMap amap = make_map(x.data_ptr(), k, m, kTileN);
  constexpr int smem = STAGES * kUnroll * (kTileM + kTileN) * kTileK * sizeof(__nv_bfloat16);
  static bool attribute_set = false;
  if (!attribute_set) {
    RuntimeDeviceCheck(cudaFuncSetAttribute(
        tiny_gemm_kernel<STAGES, INTERLEAVE>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    attribute_set = true;
  }
  const unsigned channel_tiles = (n + kTileM - 1) / kTileM;
  const unsigned token_tiles = (m + kTileN - 1) / kTileN;
  const dim3 grid = INTERLEAVE ? dim3(token_tiles, channel_tiles) : dim3(channel_tiles, token_tiles);
  LaunchKernel(grid, kThreads, device.unwrap(), smem)(
      tiny_gemm_kernel<STAGES, INTERLEAVE>, static_cast<__nv_bfloat16*>(out.data_ptr()), n, m, k, wmap, amap);
}

}  // namespace sglang
