// Stream NVFP4 (W4A16) routed experts: what nvfp4_onepass_moe.cuh computes, with the same operands
// and rounding, for forwards of up to 256 routes. A plan kernel cuts each expert's routes into
// chunks of up to 8; two PDL-chained launches follow, W13 (x -> h) and W2 (h -> y). A block owns a
// run of units (a chunk x 64 output rows x all of K), keeps the chunk's activation rows in shared
// memory and splits the run's K steps over its warps; that split sets the order of the FP32 sums.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cuda_bf16.h>

#include <cstdint>

#include "../gemm/marlin/fp4_split.cuh"
#include "wgmma.cuh"

namespace sglang {

namespace muse_spark {

namespace nvfp4_stream {

constexpr int kSize = 4096;  // K of W13 = N of W2 = N / 2 of W13: the only shape supported
constexpr int kKTiles = kSize / 16;  // K tiles (16 inputs) per expert
constexpr int kSlots = 8;  // routes per chunk: the n of the mma
constexpr int kSteps = kKTiles / 4;  // steps (quads of K tiles) per unit
constexpr int kCodeBytes = 4 * 512;  // a unit's quad: [K tile][lane] 16 B of code words (a word per tile)
constexpr int kStageBytes = kCodeBytes + 256;  // ... then its block scales, [K tile][row group] 8 B
constexpr int kActPitch = 2 * kSize + 16;  // a row in the window: the 16 B put a warp's loads on 32 banks
constexpr int kActBytes = kSlots * kActPitch;  // a chunk's activation rows
constexpr int kPartBytes = 32 * 16 * 4;  // a warp's FP32 partial sums of one unit
constexpr int kBorderUnits = 1;  // what a run across a chunk border costs, in units
constexpr int kRing13 = 1;
constexpr int kRing2 = 2;
constexpr int kMaxExperts = 256;  // local experts supported: a thread each in the plan kernel
constexpr int kMaxRoutes = 256;  // routes (tokens x top_k) supported: a thread each
constexpr int kMaxBlocks = 65535;  // blocks of a launch: a block's first slot is a 32-bit product
constexpr int kMetaHeader = 1;  // meta: [0] the number of chunks, then the chunks, then the routes

static_assert(kSlots == 8, "a chunk's routes are the 8 columns of the mma");
static_assert((kSteps & (kSteps - 1)) == 0 && kSteps >= 32, "a power of two; a step or more for each of 32 warps");
static_assert(
    kMaxRoutes == kMaxExperts && kMaxRoutes % 32 == 0 && kMaxRoutes <= 256,
    "the plan kernel has a thread per route and per local expert, and packs either into 8 bits of a word");

struct Params {
  const uint8_t* __restrict__ w;  // [E, K tiles, ...] code words (Marlin order, split layout)
  const uint8_t* __restrict__ s;  // [E, K tiles, ...] compact block scales
  const uint16_t* __restrict__ gs;  // [E] processed BF16 global scales
  const uint16_t* __restrict__ act;  // W13: x [tokens, K]; W2: h [routes, N], rows at the route index
  uint16_t* __restrict__ out;  // W13: h; W2: y [routes, K], rows at the route index (token * top_k + slot)
  const int* __restrict__ meta;  // the plan kernel's plan
  int num_routes;
  uint32_t scale_exponent_bit;  // kFp4ScaleExponentBit, in a register
};

// Plans a forward from its routing alone: one block, thread i takes route i and local expert i.
// It waits (PDL) for the kernel ahead of it before it reads the ids.
__global__ void plan_kernel(
    const int* __restrict__ ids,
    const int n,
    const int top_k,
    const int local_start,
    const int num_local,
    int* __restrict__ meta,
    int* __restrict__ lid) {
  __shared__ int count[kMaxRoutes / 32][kMaxExperts];  // routes of each local expert among a warp's routes
  __shared__ int first[kMaxExperts];  // grouped position of each expert's first route
  __shared__ int warp_sum[kMaxExperts / 32];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  device::PDLWaitPrimary<true>();
  int e = -1;
  if (tid < n) {
    const unsigned id = unsigned(ids[tid] - local_start);
    if (id < unsigned(num_local)) e = int(id);
    lid[tid] = e;
  }
#pragma unroll
  for (int w = 0; w < kMaxRoutes / 32; ++w) count[w][tid] = 0;
  __syncthreads();
  const unsigned same = __match_any_sync(0xffffffffu, e), below = same & ((1u << lane) - 1);
  if (e >= 0 && below == 0) count[warp][e] = __popc(same);
  __syncthreads();
  int rank = __popc(below), routes = 0;
#pragma unroll
  for (int w = 0; w < kMaxRoutes / 32; ++w) {
    if (e >= 0 && w < warp) rank += count[w][e];
    routes += count[w][tid];
  }
  const int own = routes | ((routes + kSlots - 1) / kSlots) << 16;
  int sum = own;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int up = __shfl_up_sync(0xffffffffu, sum, o);
    if (lane >= o) sum += up;
  }
  if (lane == 31) warp_sum[warp] = sum;
  __syncthreads();
  for (int w = 0; w < warp; ++w) sum += warp_sum[w];
  if (routes > 0) {
    const int r0 = (sum - own) & 0xFFFF, c0 = (sum - own) >> 16;
    first[tid] = r0;
    for (int k = 0; k < routes; k += kSlots) {
      meta[kMetaHeader + c0 + k / kSlots] = tid | (r0 + k) << 8 | min(kSlots, routes - k) << 16;
    }
  }
  if (tid == kMaxExperts - 1) meta[0] = sum >> 16;
  __syncthreads();
  if (e >= 0) meta[kMetaHeader + n + first[e] + rank] = tid | (tid / top_k) << 16;
}

template <bool kW13, int kRing>
__global__ void stream_kernel(const Params __grid_constant__ p) {
  extern __shared__ __align__(16) uint8_t smem[];
  constexpr int kWarpBytes = kPartBytes + kRing * kStageBytes;
  constexpr int kUnits = (kW13 ? 2 : 1) * kSize / 64;  // 64-row blocks of an expert
  constexpr uint32_t kTile = (kW13 ? 16 : 8) * kSize;  // code words of a K tile; its scales: an eighth
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wpb = blockDim.x >> 5;
  const int g = lane >> 2, t = lane & 3;
  const uint32_t exponent_bit = p.scale_exponent_bit;

  // PDL: the W13 launch waits before it reads what earlier kernels wrote (the plan included),
  // and only then triggers the W2 launch, which may thus read the plan ahead of its own wait for h.
  bool waited = false;
  auto wait = [&]() {
    if (waited) return;
    device::PDLWaitPrimary<true>();
    if constexpr (kW13) device::PDLTriggerSecondary<true>();
    waited = true;
  };
  if constexpr (kW13) {
    wait();
  } else {
    device::PDLTriggerSecondary<true>();
  }

  const int* chunks = p.meta + kMetaHeader;
  const int* pos = chunks + p.num_routes;
  constexpr unsigned kSlotsPerChunk = kUnits + kBorderUnits;
  static_assert(static_cast<uint64_t>(kMaxBlocks) * kMaxRoutes * kSlotsPerChunk < (1ull << 32), "32-bit slots");
  static_assert(kMetaHeader == 1, "lane 0 holds the number of chunks");
  const int head = p.meta[min(lane, kMetaHeader + 2 * p.num_routes - 1)];
  const unsigned slots = __shfl_sync(0xffffffffu, head, 0) * kSlotsPerChunk;
  const unsigned s0 = blockIdx.x * slots / gridDim.x, s1 = (blockIdx.x + 1) * slots / gridDim.x;
  const int u0 = s0 / kSlotsPerChunk * kUnits + min(s0 % kSlotsPerChunk, (unsigned)(kUnits));
  const int u1 = s1 / kSlotsPerChunk * kUnits + min(s1 % kSlotsPerChunk, (unsigned)(kUnits));

  uint8_t* s_warp = smem + kActBytes + warp * kWarpBytes;
  float4* part = (float4*)(s_warp) + lane * 4;
  const uint8_t* ring = s_warp + kPartBytes;
  const uint32_t ring_lane = uint32_t(__cvta_generic_to_shared(ring)) + lane * 16;
  const uint32_t scale_from = (lane >> 2) * (kTile / 8) + (lane & 3) * 16;
  const uint32_t window = uint32_t(__cvta_generic_to_shared(smem));
  const uint32_t* act_lane = (const uint32_t*)(smem + g * kActPitch) + t;

  for (int ua = u0; ua < u1;) {
    const int c = ua / kUnits, ub = min(u1, (c + 1) * kUnits);
    const int chunk = c < 32 - kMetaHeader ? __shfl_sync(0xffffffffu, head, c + kMetaHeader) : chunks[c];
    const int e = chunk & 255, r0 = (chunk >> 8) & 255, m = chunk >> 16;
    // This warp's steps [qa, qb). If it starts inside a unit and reaches that unit's end,
    // it runs those steps last and adds the earlier warps' partial sums of that unit.
    const unsigned run = (ub - ua) * kSteps;
    const int first = (ua - c * kUnits) * kSteps;
    const int qa = first + warp * run / wpb, qb = first + (warp + 1) * run / wpb;
    const int qh = (qa | (kSteps - 1)) + 1;
    const bool completes = (qa & (kSteps - 1)) != 0 && qh <= qb;
    const int q0 = completes && qh < qb ? qh : qa;

    const uint8_t* w_lane = p.w + size_t(e) * kKTiles * kTile + lane * 16;
    const uint8_t* s_lane = p.s + size_t(e) * kKTiles * (kTile / 8) + scale_from;
    uint32_t next = q0;
    int requested = qa;
    auto request = [&](const int stage) {
      const bool live = requested < qb;
      const uint32_t at = (next / kSteps) * 512 + (next % kSteps) * (4 * kTile);
      const uint32_t to = ring_lane + stage * kStageBytes;
#pragma unroll
      for (int j = 0; j < 4; ++j) cp_async16_if(to + j * 512, w_lane + at + j * kTile, live);
      cp_async16_if(to + kCodeBytes, s_lane + at / 8, live && lane < 16);
      cp_async_commit();
      ++requested;
      next = next + 1 == uint32_t(qb) ? qa : next + 1;
    };
    auto request_rows = [&]() {
      for (int i = tid; i < m * (kSize / 8); i += blockDim.x) {
        const int at = pos[r0 + i / (kSize / 8)];
        const int row = kW13 ? at >> 16 : at & 0xFFFF;
        cp_async16_if(
            window + i / (kSize / 8) * kActPitch + i % (kSize / 8) * 16,
            p.act + size_t(row) * kSize + (i % (kSize / 8)) * 8,
            true);
      }
      cp_async_commit();
    };
    const bool rows_first = waited;
    if (rows_first) request_rows();
#pragma unroll
    for (int i = 0; i < kRing; ++i) request(i);
    const nv_bfloat162 gs2 = __bfloat162bfloat162(__ushort_as_bfloat16(p.gs[e]));
    size_t orow[2];
#pragma unroll
    for (int ci = 0; ci < 2; ++ci) orow[ci] = size_t(pos[r0 + min(2 * t + ci, m - 1)] & 0xFFFF) * kSize;
    if (rows_first) {
      cp_async_wait<kRing>();
    } else {
      wait();
      request_rows();
      cp_async_wait<0>();
    }
    __syncthreads();

    float acc[4][4];
    auto write_out = [&](const int unit) {
#pragma unroll
      for (int tile = 0; tile < 4; ++tile) {
#pragma unroll
        for (int ci = 0; ci < 2; ++ci) {
          if (2 * t + ci < m) {
            nv_bfloat162 r;
            r.x = __float2bfloat16(acc[tile][ci]);
            r.y = __float2bfloat16(acc[tile][ci + 2]);
            r = __hmul2(r, gs2);
            if constexpr (kW13) {
              const float gate = __bfloat162float(r.x);
              const float silu = __fdividef(gate, 1.0f + __expf(-gate));
              p.out[orow[ci] + 8 * (4 * unit + tile) + g] =
                  __bfloat16_as_ushort(__float2bfloat16(silu * __bfloat162float(r.y)));
            } else {
              uint16_t* o = p.out + orow[ci] + 16 * (4 * unit + tile) + g;
              o[0] = __bfloat16_as_ushort(r.x);  // row g
              o[8] = __bfloat16_as_ushort(r.y);  // row g + 8
            }
          }
        }
      }
    };

    int stage = 0;
    for (int q = q0, left = qb - qa; left > 0;) {
      const int end = min(qb, (q | (kSteps - 1)) + 1);
      const bool whole = end - q == kSteps, kept = completes && q == qa;
      left -= end - q;
#pragma unroll
      for (int tile = 0; tile < 4; ++tile) {
#pragma unroll
        for (int ci = 0; ci < 4; ++ci) acc[tile][ci] = 0.0f;
      }
      const uint32_t* b_p = act_lane + (q % kSteps) * 32;
#pragma unroll 1
      for (; q < end; ++q, b_p += 32) {
        uint32_t bj[4][2];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          bj[j][0] = b_p[8 * j];
          bj[j][1] = b_p[8 * j + 4];
        }
        cp_async_wait<kRing - 1>();
        const uint8_t* st = ring + stage * kStageBytes;
        uint4 cw[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) cw[j] = *(const uint4*)(st + j * 512 + lane * 16);
        uint2 sw[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) sw[j] = *(const uint2*)(st + kCodeBytes + j * 64 + g * 8);
        request(stage);  // the stage is in registers (the loads cannot move below the copies): refill it
        stage = stage + 1 == kRing ? 0 : stage + 1;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t words[4] = {cw[j].x, cw[j].y, cw[j].z, cw[j].w};
#pragma unroll
          for (int tile = 0; tile < 4; ++tile) {
            uint32_t sc[2];
            device::marlin::dequant_fp4_compact_scales_bf16(tile < 2 ? sw[j].x : sw[j].y, exponent_bit, sc);
            uint32_t codes[4];
            device::marlin::dequant_fp4_split_bf16(words[tile], codes);
            const nv_bfloat16* sh = (const nv_bfloat16*)(&sc[tile & 1]);
            const nv_bfloat16 slo = sh[0], shi = sh[1];
            uint32_t a[4];
            a[0] = scaled(codes[0], slo);  // row g,     inputs 2t, 2t + 1
            a[1] = scaled(codes[2], shi);  // row g + 8, inputs 2t, 2t + 1
            a[2] = scaled(codes[1], slo);  // row g,     inputs 2t + 8, 2t + 9
            a[3] = scaled(codes[3], shi);  // row g + 8, inputs 2t + 8, 2t + 9
            mma_m16n8k16(acc[tile], a, bj[j][0], bj[j][1]);
          }
        }
      }
      if (whole) {
        write_out(q / kSteps - 1);
      } else if (!kept) {
#pragma unroll
        for (int tile = 0; tile < 4; ++tile) {
          part[tile] = make_float4(acc[tile][0], acc[tile][1], acc[tile][2], acc[tile][3]);
        }
      }
      if (q == qb) q = qa;
    }
    __syncthreads();

    if (completes) {
      for (int w = warp - 1; w >= 0; --w) {
        const float4* o = (const float4*)(smem + kActBytes + w * kWarpBytes) + lane * 4;
#pragma unroll
        for (int tile = 0; tile < 4; ++tile) {
          const float4 v = o[tile];
          acc[tile][0] += v.x;
          acc[tile][1] += v.y;
          acc[tile][2] += v.z;
          acc[tile][3] += v.w;
        }
        if (w * run < unsigned(qh - kSteps - first + 1) * wpb) break;  // warp w began the unit
      }
      write_out(qa / kSteps);
    }
    __syncthreads();
    ua = ub;
  }
  wait();
}

}  // namespace nvfp4_stream

}  // namespace muse_spark

inline void muse_spark_nvfp4_stream_route(
    tvm::ffi::TensorView ids,  // [n] int32: the global expert of each route (token * top_k + slot)
    tvm::ffi::TensorView meta,  // [kMetaHeader + 2 * n] int32
    tvm::ffi::TensorView lid,  // [n] int32
    int64_t top_k,
    int64_t local_start,
    int64_t num_local) {
  using namespace host;
  namespace k = muse_spark::nvfp4_stream;

  SymbolicSize n_{"n"};
  SymbolicSize meta_{"meta"};
  SymbolicDevice device_;
  device_.set_options<kDLCUDA>();
  TensorMatcher({n_}).with_dtype<int32_t>().with_device(device_).verify(ids);
  TensorMatcher({meta_}).with_dtype<int32_t>().with_device(device_).verify(meta);
  TensorMatcher({n_}).with_dtype<int32_t>().with_device(device_).verify(lid);
  const int64_t n = n_.unwrap();
  RuntimeCheck(n <= k::kMaxRoutes && num_local > 0 && num_local <= k::kMaxExperts, "too many routes or experts");
  RuntimeCheck(top_k > 0 && n % top_k == 0 && meta_.unwrap() == k::kMetaHeader + 2 * n, "bad top_k or meta");
  LaunchKernel(dim3(1), k::kMaxRoutes, device_.unwrap())
      .enable_pdl(true)(
          k::plan_kernel,
          (const int*)(ids.data_ptr()),
          (int)(n),
          (int)(top_k),
          (int)(local_start),
          (int)(num_local),
          (int*)(meta.data_ptr()),
          (int*)(lid.data_ptr()));
}

inline void muse_spark_nvfp4_stream_gemm(
    tvm::ffi::TensorView x,  // [tokens, K] bf16
    tvm::ffi::TensorView h,  // [n, N] bf16 scratch
    tvm::ffi::TensorView y,  // [n, K] bf16
    tvm::ffi::TensorView w13,  // [E, K / 16, 2 * 2N] int32, split layout, gate/up interleaved
    tvm::ffi::TensorView s13,  // [E, K / 16, 2N] compact block scales (bytes)
    tvm::ffi::TensorView gs13,  // [E] bf16
    tvm::ffi::TensorView w2,  // [E, N / 16, 2 * K] int32
    tvm::ffi::TensorView s2,  // [E, N / 16, K]
    tvm::ffi::TensorView gs2,  // [E] bf16
    tvm::ffi::TensorView meta,  // [kMetaHeader + 2 * n] int32
    int64_t top_k,
    int64_t blocks,  // per launch
    int64_t warps) {  // per block
  using namespace host;
  namespace k = muse_spark::nvfp4_stream;

  SymbolicSize tokens{"tokens"};
  SymbolicSize n_{"n"};
  SymbolicSize E{"num_experts"};
  SymbolicSize K{"size"};
  SymbolicSize KT{"k_tiles"};
  SymbolicSize N13{"w13_scales"};
  SymbolicSize W13{"w13_words"};
  SymbolicSize W2{"w2_words"};
  SymbolicSize meta_{"meta"};
  SymbolicDevice device_;
  device_.set_options<kDLCUDA>();
  TensorMatcher({tokens, K}).with_dtype<bf16_t>().with_device(device_).verify(x);
  TensorMatcher({n_, K}).with_dtype<bf16_t>().with_device(device_).verify(h);
  TensorMatcher({n_, K}).with_dtype<bf16_t>().with_device(device_).verify(y);
  TensorMatcher({E, KT, W13}).with_dtype<int32_t>().with_device(device_).verify(w13);
  TensorMatcher({E, KT, N13}).with_dtype<uint8_t>().with_device(device_).verify(s13);
  TensorMatcher({E}).with_dtype<bf16_t>().with_device(device_).verify(gs13);
  TensorMatcher({E, KT, W2}).with_dtype<int32_t>().with_device(device_).verify(w2);
  TensorMatcher({E, KT, K}).with_dtype<uint8_t>().with_device(device_).verify(s2);
  TensorMatcher({E}).with_dtype<bf16_t>().with_device(device_).verify(gs2);
  TensorMatcher({meta_}).with_dtype<int32_t>().with_device(device_).verify(meta);
  RuntimeCheck(
      K.unwrap() == k::kSize && KT.unwrap() == k::kKTiles && W13.unwrap() == 4 * k::kSize &&
          N13.unwrap() == 2 * k::kSize && W2.unwrap() == 2 * k::kSize,
      "the stream expert kernel is built for hidden and intermediate size ", k::kSize);
  const int64_t n = n_.unwrap();
  RuntimeCheck(top_k > 0 && n == tokens.unwrap() * top_k, "h and y must hold one row per route");
  RuntimeCheck(n <= k::kMaxRoutes && meta_.unwrap() == k::kMetaHeader + 2 * n, "meta is not a plan of these routes");
  RuntimeCheck(blocks >= 1 && blocks <= k::kMaxBlocks && warps >= 1 && warps <= 32, "bad launch plan");
  int max_smem = 0;
  CHECK_CUDA(cudaDeviceGetAttribute(&max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, device_.unwrap().device_id));
  for (const auto* t : {&x, &h, &y, &w13, &s13, &w2, &s2}) {
    RuntimeCheck(
        t->is_contiguous() && (uintptr_t)(t->data_ptr()) % 16 == 0,
        "tensors must be contiguous and 16-byte aligned");
  }

  k::Params params{
      .w = (const uint8_t*)(w13.data_ptr()),
      .s = (const uint8_t*)(s13.data_ptr()),
      .gs = (const uint16_t*)(gs13.data_ptr()),
      .act = (const uint16_t*)(x.data_ptr()),
      .out = (uint16_t*)(h.data_ptr()),
      .meta = (const int*)(meta.data_ptr()),
      .num_routes = int(n),
      .scale_exponent_bit = device::marlin::kFp4ScaleExponentBit,
  };
  const dim3 grid((unsigned)(blocks));
  const unsigned threads = unsigned(warps) * 32;
  auto launch = [&](auto kernel, const int ring) {
    const int smem = k::kActBytes + int(warps) * (k::kPartBytes + ring * k::kStageBytes);
    RuntimeCheck(smem <= max_smem, "a block of ", warps, " warps needs ", smem, " B of shared memory");
    CHECK_CUDA(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    LaunchKernel(grid, threads, device_.unwrap(), smem).enable_pdl(true)(kernel, params);
  };
  launch(k::stream_kernel<true, k::kRing13>, k::kRing13);
  params.w = (const uint8_t*)(w2.data_ptr());
  params.s = (const uint8_t*)(s2.data_ptr());
  params.gs = (const uint16_t*)(gs2.data_ptr());
  params.act = params.out;
  params.out = (uint16_t*)(y.data_ptr());
  launch(k::stream_kernel<false, k::kRing2>, k::kRing2);
}

}  // namespace sglang
