// Split-BF16 router logits of Muse Spark for up to 128 tokens: out[T, 256] fp32 = x[T, 8192] bf16 @ (hi + lo)^T, where
// hi and lo [256, 8192] bf16 are the BF16 pair of the router's FP32 weights, with FP32 accumulation, as the two cuBLAS
// calls of forward_split2. One launch streams each weight once through the TMA into SS-wgmma, one CTA per (row tile,
// K split), and stores FP32 partials; no CTA waits on another. A second launch sums the partials in a fixed split
// order, so every launch and every rank gets the same bits.
//
// Derived from the rk route of muse_bf16_proj.py of https://github.com/vjeux/okc-2026, commit f35a41e.
// Copyright vjeux. Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in
// compliance with the License. You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0.
// Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
// an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
// specific language governing permissions and limitations under the License.
// Modified for SGLang: ported to tvm-ffi and load_jit; one tile holds all 128 tokens, so a weight is read once; hi and
// lo accumulate apart, as the cuBLAS pair does; the order-dependent atomic adds, the clear and the wait between CTAs
// are gone.

#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/optional.h>

#include <cudaTypedefs.h>
#include <cuda_bf16.h>

#define U32(x) static_cast<uint32_t>(x)
#define U64(x) static_cast<uint64_t>(x)
#define I64(x) static_cast<int64_t>(x)
#define I32(x) static_cast<int>(x)
#define UI(x) static_cast<unsigned int>(x)
#define UNROLL _Pragma("unroll")

namespace sglang {

namespace device::router_stream {

inline constexpr int
    kHidden = 8192,
    kExperts = 256, kTileRows = 64, kRowTiles = kExperts / kTileRows, kBlockK = 64, kBlocks = kHidden / kBlockK,
    // The 128B swizzle's row: 64 k of BF16.
    kRowBytes = kBlockK * 2, kWeightStageBytes = 2 * kTileRows * kRowBytes,
    // Consumer warpgroup and one producer warp.
    kConsumers = 128, kThreads = kConsumers + 32,
    // Tokens of one wgmma C operand, at least T. Swept on H200 beside the pooler: a 64-token build gains nothing at
    // T <= 64.
    kTileTokens = 128, kStageBytes = kWeightStageBytes + kTileTokens * kRowBytes,
    // Stages in flight per CTA, same sweep: 3 starve the stream at 8 splits, more only take smem.
    kStages = 4,
    // Floats per token in the epilogue's transpose; upstream's value, it keeps the row writes off one smem bank.
    kTransposePitch = 68;

struct Params {
  CUtensorMap map_w;
  CUtensorMap map_x;
  float* partials;  // [S, T, 256]
  int num_tokens;
  // K blocks of each CTA, so that none runs an integer divide from a cold instruction cache.
  int blocks_per_split;
};

extern __shared__ __align__(1024) unsigned char smem_raw[];

SGL_DEVICE uint32_t smem_u32(const void* p) {
  return U32(__cvta_generic_to_shared(p));
}
SGL_DEVICE void mbar_init(uint32_t bar) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(bar) : "memory");
}
SGL_DEVICE void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar) : "memory");
}
SGL_DEVICE void mbar_expect(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(bytes) : "memory");
}
SGL_DEVICE void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n" ::
          "r"(bar),
      "r"(parity)
      : "memory");
}
SGL_DEVICE void tma_2d(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], "
      "[%2];\n" ::"r"(dst),
      "l"(map),
      "r"(bar),
      "r"(c0),
      "r"(c1)
      : "memory");
}
// K-major tile, 128 B rows, 128B swizzle.
SGL_DEVICE uint64_t wgmma_desc(uint32_t smem_addr) {
  return U64((smem_addr & 0x3FFFFu) >> 4) | (uint64_t{1} << 16) | (uint64_t{64} << 32) | (uint64_t{1} << 62);
}

#define ACC8(i)                                                                                               \
  "+f"(d[i]), "+f"(d[i + 1]), "+f"(d[i + 2]), "+f"(d[i + 3]), "+f"(d[i + 4]), "+f"(d[i + 5]), "+f"(d[i + 6]), \
      "+f"(d[i + 7])
SGL_DEVICE void wgmma_m64n128k16(float* d, uint64_t a, uint64_t b) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {"
      "%0, %1, %2, %3, %4, %5, %6, %7, "
      "%8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, "
      "%24, %25, %26, %27, %28, %29, %30, %31, "
      "%32, %33, %34, %35, %36, %37, %38, %39, "
      "%40, %41, %42, %43, %44, %45, %46, %47, "
      "%48, %49, %50, %51, %52, %53, %54, %55, "
      "%56, %57, %58, %59, %60, %61, %62, %63}, "
      "%64, %65, 1, 1, 1, 0, 0;\n"
      : ACC8(0), ACC8(8), ACC8(16), ACC8(24), ACC8(32), ACC8(40), ACC8(48), ACC8(56)
      : "l"(a), "l"(b));
}

/**
 * \brief One CTA: this K split of one row tile against all tokens, into its partial.
 *
 * Rows of x past T are out of the tensor map's bounds and read as zeros.
 */
__global__ void __launch_bounds__(kThreads, 1) router_stream_kernel(const __grid_constant__ Params p) {
  constexpr int kRegs = kTileTokens / 2;
  static_assert(kStages * kStageBytes >= kTileTokens * kTransposePitch * 4, "the transpose reuses the idle ring");

  const uint32_t raw = smem_u32(smem_raw);
  const uint32_t base = (raw + 1023u) & ~1023u;
  const uint32_t full = base + kStages * kStageBytes;
  const uint32_t empty = full + 8 * kStages;
  const int row_tile = blockIdx.x & (kRowTiles - 1);
  const int split = blockIdx.x >> 2;
  const int first_block = split * p.blocks_per_split;
  const int tid = threadIdx.x;

  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n" ::"l"(&p.map_w) : "memory");
    asm volatile("prefetch.tensormap [%0];\n" ::"l"(&p.map_x) : "memory");
    UNROLL for (int i = 0; i < kStages; ++i) {
      mbar_init(full + 8 * i);
      mbar_init(empty + 8 * i);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  if (tid >= kConsumers) {
    if (tid == kConsumers) {
      for (int i = 0; i < p.blocks_per_split; ++i) {
        const int slot = i % kStages;
        if (i >= kStages) mbar_wait(empty + 8 * slot, ((i / kStages) - 1) & 1);
        const uint32_t bar = full + 8 * slot;
        const uint32_t stage = base + slot * kStageBytes;
        mbar_expect(bar, kStageBytes);
        tma_2d(stage, &p.map_w, bar, 0, ((row_tile * kBlocks + first_block + i) * 2) * kTileRows);
        tma_2d(stage + kWeightStageBytes, &p.map_x, bar, (first_block + i) * kBlockK, 0);
      }
    }
    return;
  }

  // Register i of a thread: token (i / 4) * 8 + (lane & 3) * 2 + (i & 1),
  // row warp * 16 + lane / 4 + ((i >> 1) & 1) * 8.
  float d[kRegs];
  float d_lo[kRegs];
  UNROLL for (int i = 0; i < kRegs; ++i) {
    d[i] = 0.f;
    d_lo[i] = 0.f;
  }

  for (int i = 0; i < p.blocks_per_split; ++i) {
    const int slot = i % kStages;
    mbar_wait(full + 8 * slot, (i / kStages) & 1);
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    const uint32_t hi = base + slot * kStageBytes;
    const uint32_t lo = hi + kTileRows * kRowBytes;
    const uint32_t xs = hi + kWeightStageBytes;
    UNROLL for (int k16 = 0; k16 < 4; ++k16) {
      wgmma_m64n128k16(d, wgmma_desc(hi + 32 * k16), wgmma_desc(xs + 32 * k16));
      wgmma_m64n128k16(d_lo, wgmma_desc(lo + 32 * k16), wgmma_desc(xs + 32 * k16));
    }
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
    if (i > 0 && tid == 0) mbar_arrive(empty + 8 * ((i - 1) % kStages));
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
  UNROLL for (int i = 0; i < kRegs; ++i) {
    asm volatile("" : "+f"(d[i]), "+f"(d_lo[i])::"memory");
    d[i] += d_lo[i];
  }

  // [token][row] in the ring, idle now that every stage was waited for, then 16 B row-major stores.
  float* transposed = reinterpret_cast<float*>(smem_raw + (base - raw));
  const int row = (tid >> 5) * 16 + ((tid & 31) >> 2);
  UNROLL for (int g = 0; g < kTileTokens / 8; ++g) {
    const int token = g * 8 + (tid & 3) * 2;
    transposed[token * kTransposePitch + row] = d[g * 4];
    transposed[(token + 1) * kTransposePitch + row] = d[g * 4 + 1];
    transposed[token * kTransposePitch + row + 8] = d[g * 4 + 2];
    transposed[(token + 1) * kTransposePitch + row + 8] = d[g * 4 + 3];
  }
  asm volatile("bar.sync 1, 128;\n" ::: "memory");

  float* partial = p.partials + I64(split) * p.num_tokens * kExperts + row_tile * kTileRows;
  for (int idx = tid; idx < kTileTokens * (kTileRows / 4); idx += kConsumers) {
    const int token = idx >> 4;
    const int quad = idx & 15;
    if (token < p.num_tokens) {
      *reinterpret_cast<float4*>(partial + I64(token) * kExperts + quad * 4) =
          *reinterpret_cast<const float4*>(transposed + token * kTransposePitch + quad * 4);
    }
  }
}

/// \brief One CTA per token, one thread per 4 experts: the fixed-order sum of the splits' partials.
__global__ void __launch_bounds__(kExperts / 4) router_stream_sum_kernel(
    const float* __restrict__ partials, float* __restrict__ out, int num_tokens, int num_splits) {
  const int64_t offset = I64(blockIdx.x) * kExperts + threadIdx.x * 4;
  const int64_t split_stride = I64(num_tokens) * kExperts;
  float4 sum = *reinterpret_cast<const float4*>(partials + offset);
  for (int split = 1; split < num_splits; ++split) {
    const float4 v = *reinterpret_cast<const float4*>(partials + split * split_stride + offset);
    sum.x += v.x;
    sum.y += v.y;
    sum.z += v.z;
    sum.w += v.w;
  }
  *reinterpret_cast<float4*>(out + offset) = sum;
}

}  // namespace device::router_stream

namespace host::router_stream {

using namespace device::router_stream;
using TV = tvm::ffi::TensorView;

inline CUtensorMap encode_tile(const void* base, uint64_t cols, uint64_t rows, uint32_t box_rows) {
  CUtensorMap map;
  const uint64_t dims[2] = {cols, rows};
  const uint64_t strides[1] = {cols * 2};
  const uint32_t box[2] = {kBlockK, box_rows};
  const uint32_t elem_stride[2] = {1, 1};
  RuntimeDeviceCheck(cuTensorMapEncodeTiled(
      &map,
      CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
      2,
      const_cast<void*>(base),
      dims,
      strides,
      box,
      elem_stride,
      CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_128B,
      CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
  return map;
}

inline void launch(TV x, TV weights, tvm::ffi::Optional<TV> out, TV workspace, int64_t num_splits) {
  auto T = SymbolicSize{"num_tokens"};
  auto W = SymbolicSize{"workspace"};
  auto device_ = SymbolicDevice{};
  device_.set_options<kDLCUDA>();
  TensorMatcher({T, int64_t{kHidden}}).with_dtype<bf16_t>().with_device(device_).verify(x);
  if (out.has_value()) {
    TensorMatcher({T, int64_t{kExperts}})
        .with_dtype<fp32_t>()
        .with_device(device_)
        .ensure_alignment(16)
        .verify(out.value());
  }
  TensorMatcher({int64_t{kRowTiles * kBlocks * 2 * kTileRows}, int64_t{kBlockK}})
      .with_dtype<bf16_t>()
      .with_device(device_)
      .verify(weights);
  TensorMatcher({W}).with_dtype<fp32_t>().with_device(device_).ensure_alignment(16).verify(workspace);
  const int64_t num_tokens = T.unwrap();
  const DLDevice device = device_.unwrap();
  CHECK_HOST(num_tokens >= 1 && num_tokens <= kTileTokens) << "unsupported token count " << num_tokens;
  CHECK_HOST(num_splits >= 1 && num_splits <= kBlocks && kBlocks % num_splits == 0)
      << "unsupported split count " << num_splits;
  CHECK_HOST(W.unwrap() >= num_splits * num_tokens * kExperts) << "workspace too small";

  // The driver-API encoder below needs this thread's context current, which a runtime call guarantees.
  int current_device;
  RuntimeDeviceCheck(cudaGetDevice(&current_device));
  Params p{};
  p.map_w = encode_tile(weights.data_ptr(), kBlockK, kRowTiles * kBlocks * 2 * kTileRows, 2 * kTileRows);
  p.map_x = encode_tile(x.data_ptr(), kHidden, U64(num_tokens), kTileTokens);
  p.partials = static_cast<float*>(workspace.data_ptr());
  p.num_tokens = I32(num_tokens);
  p.blocks_per_split = kBlocks / I32(num_splits);

  constexpr std::size_t kSmem = 1024 + static_cast<std::size_t>(kStages) * kStageBytes + 16 * kStages;
  RuntimeDeviceCheck(
      cudaFuncSetAttribute(router_stream_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, I32(kSmem)));
  LaunchKernel(UI(kRowTiles * num_splits), UI(kThreads), device, kSmem)(router_stream_kernel, p);
  // Without out, the partials are the result: the routing kernel sums them itself (muse_spark/routing.cuh).
  if (!out.has_value()) return;
  float* const logits = static_cast<float*>(out.value().data_ptr());
  LaunchKernel(UI(num_tokens), UI(kExperts / 4), device)(
      router_stream_sum_kernel, p.partials, logits, I32(num_tokens), I32(num_splits));
}

}  // namespace host::router_stream

/**
 * \brief out = x @ (hi + lo)^T for the router's BF16 pair; see the top of this file.
 *
 * \param x          [T, 8192] bf16, T <= 128
 * \param weights    [4 * 128 * 2 * 64, 64] bf16: [row tile][K block][hi, lo][row][k]
 * \param out        [T, 256] fp32, or none: then the stream launch alone runs, and the result is workspace's partials
 * \param workspace  fp32, at least [S, T, 256]
 * \param num_splits S, K splits per row tile, dividing 128
 */
void muse_spark_router_stream(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView weights,
    tvm::ffi::Optional<tvm::ffi::TensorView> out,
    tvm::ffi::TensorView workspace,
    int64_t num_splits) {
  try {
    host::router_stream::launch(x, weights, out, workspace, num_splits);
  } catch (...) {
    // A failed CUDA call also stays this thread's last error, which the next launch anywhere (PyTorch's included)
    // would report as its own: clear it, so that a caller that catches the failure can go on with the path it had.
    static_cast<void>(cudaGetLastError());
    throw;
  }
}

}  // namespace sglang
