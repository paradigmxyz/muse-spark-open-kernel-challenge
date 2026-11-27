#pragma once

#include <cooperative_groups.h>
#include <sgl_kernel/cta.cuh>
#include <sgl_kernel/math.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <sgl_kernel/distributed/communicator.cuh>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/extra/stl.h>
#include <optional>

#include <algorithm>
#include <cstdint>

namespace sglang {
namespace muse_hopper_moe {

using namespace device;

SGL_DEVICE uint32_t smem_u32addr(const void* smem_ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
}

SGL_DEVICE uint64_t make_smem_desc_swizzle128(const void* ptr) {
  const uint32_t addr = smem_u32addr(ptr);
  uint64_t desc = 0;
  desc |= static_cast<uint64_t>((addr & 0x3FFFFu) >> 4);
  desc |= (static_cast<uint64_t>(1) << 16);
  desc |= (static_cast<uint64_t>(64) << 32);  // SBO = (8 * 128B) >> 4 = 64
  desc |= (static_cast<uint64_t>(1) << 62);   // 1 = SWIZZLE_128B
  return desc;
}

SGL_DEVICE void cp_async_cg_16(void* smem_dst, const void* gmem_src) {
  const uint32_t dst = smem_u32addr(smem_dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(gmem_src));
}

SGL_DEVICE void cp_async_stream_16(void* smem_dst, const void* gmem_src) {
  const uint32_t dst = smem_u32addr(smem_dst);
  uint64_t policy;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(policy));
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n"
               :: "r"(dst), "l"(gmem_src), "l"(policy));
}

SGL_DEVICE void cp_async_pin_16(void* smem_dst, const void* gmem_src) {
  const uint32_t dst = smem_u32addr(smem_dst);
  uint64_t policy;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(policy));
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n"
               :: "r"(dst), "l"(gmem_src), "l"(policy));
}

SGL_DEVICE void cp_async_ca_16(void* smem_dst, const void* gmem_src) {
  const uint32_t dst = smem_u32addr(smem_dst);
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(gmem_src));
}

SGL_DEVICE void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int kRemain>
SGL_DEVICE void cp_async_wait_group() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(kRemain) : "memory");
}

SGL_DEVICE void wgmma_fence() {
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}

SGL_DEVICE void wgmma_commit() {
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}

template <int kRemain>
SGL_DEVICE void wgmma_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(kRemain) : "memory");
}

template <int kN>
SGL_DEVICE void wgmma_m64nNk16_bf16(
    float (&d)[kN / 2], const uint32_t (&a)[4], uint64_t desc_b) {
  if constexpr (kN == 8) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, p, 1, 1, 0;\n"
        "}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc_b));
  } else if constexpr (kN == 16) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, p, 1, 1, 0;\n"
        "}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
          "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc_b));
  } else if constexpr (kN == 32) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
        "{%16,%17,%18,%19}, %20, p, 1, 1, 0;\n"
        "}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
          "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
          "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
          "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc_b));
  } else if constexpr (kN == 24) {
    asm volatile(
        "{ .reg .pred p; setp.ne.b32 p, 1, 0; "
        "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, "
        "{%12,%13,%14,%15}, %16, p, 1, 1, 0; }"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
          "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
          "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc_b));
  } else if constexpr (kN == 48) {
    asm volatile(
        "{ .reg .pred p; setp.ne.b32 p, 1, 0; "
        "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23}, "
        "{%24,%25,%26,%27}, %28, p, 1, 1, 0; }"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
          "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
          "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
          "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc_b));
  } else {
    static_assert(kN == 64);
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
        "{%32,%33,%34,%35}, %36, p, 1, 1, 0;\n"
        "}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
          "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
          "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
          "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
          "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc_b));
  }
}

SGL_DEVICE uint32_t pack8_wgmma_e2m1(
    const uint8_t* w_r0, const uint8_t* w_r1, int k_base, int t, bool zero0, bool zero1) {
  // E2M1 maps exactly to BF16 bits 15 (sign) and 8:6 (magnitude)
  // after the fixed exponent adjustment applied to the scale. Rotate those
  // bits into disjoint positions offline so each multiply needs only a mask
  // and a rotation. The fourth pair fills the two remaining bit fields.
  auto bf16_pair = [](uint8_t byte) {
    const uint32_t low = ((byte & 8u) << 12) | ((byte & 7u) << 6);
    const uint32_t high = ((byte & 0x80u) << 8) | ((byte & 0x70u) << 2);
    return low | (high << 16);
  };
  const int k = (k_base + 2 * t) / 2;
  const uint32_t a = zero0 ? 0u : bf16_pair(w_r0[k]);
  const uint32_t b = zero1 ? 0u : bf16_pair(w_r1[k]);
  const uint32_t c = zero0 ? 0u : bf16_pair(w_r0[k + 4]);
  const uint32_t d = zero1 ? 0u : bf16_pair(w_r1[k + 4]);
  return a | __funnelshift_l(b, b, 6) | __funnelshift_l(c, c, 10)
      | __funnelshift_l(d & 0x00400040u, d & 0x00400040u, 4)
      | __funnelshift_l(d & 0x81808180u, d & 0x81808180u, 12);
}

SGL_DEVICE uint8_t e4m3_to_packed_e5m3(uint8_t s_b) {
  if ((s_b & 0x7Fu) == 0u) return 0u;
  const __nv_fp8_e4m3 fp8_val = *reinterpret_cast<const __nv_fp8_e4m3*>(&s_b);
  const float f = fabsf(static_cast<float>(fp8_val)) * 3.3230699894622896822595176507009e+35f;  // * 2^118
  const nv_bfloat16 bf = __float2bfloat16_rn(f);
  const uint16_t bits = *reinterpret_cast<const uint16_t*>(&bf);
  return static_cast<uint8_t>((bits >> 4) & 0xFFu);
}

SGL_DEVICE uint4 unpack_sf2_to_bf16x2_x4(uint2 sf2) {
  constexpr uint32_t kMask = 0x0FF00FF0u;
  constexpr uint32_t kExpTop = 0x70007000u;
  return make_uint4(
      ((sf2.x >> 4) & kMask) | kExpTop,
      ((sf2.y >> 4) & kMask) | kExpTop,
      ((sf2.x << 4) & kMask) | kExpTop,
      ((sf2.y << 4) & kMask) | kExpTop);
}

SGL_DEVICE void dequant8_wgmma_bf16pair(uint32_t q, uint32_t sp_bits, uint32_t (&a)[4]) {
  const nv_bfloat162 sp = *reinterpret_cast<const nv_bfloat162*>(&sp_bits);
  const nv_bfloat162 s_r0 = __low2bfloat162(sp);
  const nv_bfloat162 s_r1 = __high2bfloat162(sp);
  constexpr uint32_t kPairMask = 0x81c081c0u;
  const uint32_t raw[4] = {
      q & kPairMask,
      __funnelshift_r(q, q, 6) & kPairMask,
      __funnelshift_r(q, q, 10) & kPairMask,
      (__funnelshift_r(q, q, 4) & 0x00400040u) | (__funnelshift_r(q, q, 12) & 0x81808180u),
  };
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const nv_bfloat162 v = __hmul2(*reinterpret_cast<const nv_bfloat162*>(&raw[i]), (i & 1) ? s_r1 : s_r0);
    a[i] = *reinterpret_cast<const uint32_t*>(&v);
  }
}

// ============================================================================
// 1. Offline Weight + Scale Repacker (kNTiles=64 for BOTH GEMM1 & GEMM2!)
//    Pre-converts E4M3 scales into 1-byte E5M3 (bf16(sf * 2^118) >> 4) so
//    runtime uses uint2 (8B) scales with ZERO F2FP and 1 HMUL2 per bf16x2!
// ============================================================================
template <bool kIsGated>
__global__ void __launch_bounds__(kIsGated ? 256 : 128) repack_nvfp4_hopper_kernel(
    const uint8_t* __restrict__ w_raw,
    const uint8_t* __restrict__ sf_raw,
    uint4* __restrict__ w_out,
    uint2* __restrict__ sf_out) {
  constexpr int kK = 4096;
  constexpr int kNTiles = 64;
  constexpr int kRowsTotal = kIsGated ? 8192 : 4096;
  constexpr int kKSteps = 64;
  constexpr int kThreads = kIsGated ? 256 : 128;
  constexpr int kSfElems = kIsGated ? 64 : 32;

  const int ks = blockIdx.x;
  const int n_tile = blockIdx.y;
  const int expert = blockIdx.z;
  const int tid = threadIdx.x;
  const int wg = tid >> 7;
  const int tid_wg = tid & 127;
  const int w = tid_wg >> 5;
  const int lane = tid_wg & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  const uint8_t* w_exp = w_raw + static_cast<int64_t>(expert) * kRowsTotal * (kK / 2);
  const uint8_t* sf_exp = sf_raw + static_cast<int64_t>(expert) * kRowsTotal * (kK / 16);
  const int64_t tile_idx = (static_cast<int64_t>(expert) * kNTiles + n_tile) * kKSteps + ks;

  const int base_row = kIsGated ? ((wg ? 4096 : 0) + n_tile * 64) : (n_tile * 64);
  const int r0 = base_row + w * 16 + g;
  const int r1 = r0 + 8;

  const uint8_t* wr0 = w_exp + static_cast<int64_t>(r0) * (kK / 2);
  const uint8_t* wr1 = w_exp + static_cast<int64_t>(r1) * (kK / 2);
  const uint8_t* sr0 = sf_exp + static_cast<int64_t>(r0) * (kK / 16) + ks * 4;
  const uint8_t* sr1 = sf_exp + static_cast<int64_t>(r1) * (kK / 16) + ks * 4;

  uint4 pw;
  pw.x = pack8_wgmma_e2m1(wr0, wr1, ks * 64 + 0,  t, (sr0[0] & 0x7Fu) == 0u, (sr1[0] & 0x7Fu) == 0u);
  pw.y = pack8_wgmma_e2m1(wr0, wr1, ks * 64 + 16, t, (sr0[1] & 0x7Fu) == 0u, (sr1[1] & 0x7Fu) == 0u);
  pw.z = pack8_wgmma_e2m1(wr0, wr1, ks * 64 + 32, t, (sr0[2] & 0x7Fu) == 0u, (sr1[2] & 0x7Fu) == 0u);
  pw.w = pack8_wgmma_e2m1(wr0, wr1, ks * 64 + 48, t, (sr0[3] & 0x7Fu) == 0u, (sr1[3] & 0x7Fu) == 0u);
  w_out[tile_idx * kThreads + tid] = pw;

  if (t == 0) {
    const uint32_t s00 = e4m3_to_packed_e5m3(sr0[0]);
    const uint32_t s01 = e4m3_to_packed_e5m3(sr0[1]);
    const uint32_t s02 = e4m3_to_packed_e5m3(sr0[2]);
    const uint32_t s03 = e4m3_to_packed_e5m3(sr0[3]);
    const uint32_t s10 = e4m3_to_packed_e5m3(sr1[0]);
    const uint32_t s11 = e4m3_to_packed_e5m3(sr1[1]);
    const uint32_t s12 = e4m3_to_packed_e5m3(sr1[2]);
    const uint32_t s13 = e4m3_to_packed_e5m3(sr1[3]);
    uint2 psf;
    psf.x = (s10 << 24) | (s12 << 16) | (s00 << 8) | s02;
    psf.y = (s11 << 24) | (s13 << 16) | (s01 << 8) | s03;
    sf_out[tile_idx * kSfElems + wg * 32 + w * 8 + g] = psf;
  }
}

// ============================================================================
// 2. Variable-M Chunk Metadata Builder (outputs num_chunks_out[0]=chunks, [1]=routes)
// ============================================================================
template <int kLocalExperts = 32, bool kUsePDL = true>
__global__ void __launch_bounds__(256) moe_build_chunks_local32_kernel(
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ local_start_ptr,
    int32_t* __restrict__ slot_dense_pos,
    int32_t* __restrict__ sorted_route_ids,
    int4* __restrict__ chunk_info,
    int32_t* __restrict__ num_chunks_out,
    int numel,
    int chunk_max_m) {
  __shared__ int counts[kLocalExperts];
  __shared__ int exp_offsets[kLocalExperts + 1];
  __shared__ int chunk_offsets[kLocalExperts + 1];
  __shared__ int cursors[kLocalExperts];

  const int tid = threadIdx.x;
  if (tid < kLocalExperts) counts[tid] = 0;
  const int local_start = __ldg(local_start_ptr);
  PDLWaitPrimary<kUsePDL>();
  __syncthreads();

  if (numel <= 4096) {
    int item_lid[16];
    int item_rank[16];
#pragma unroll
    for (int r = 0; r < 16; ++r) {
      const int idx = tid + r * 256;
      if (idx < numel) {
        const int gid = topk_ids[idx];
        const uint32_t rel = static_cast<uint32_t>(gid - local_start);
        const int lid = (rel < static_cast<uint32_t>(kLocalExperts)) ? static_cast<int>(rel) : -1;
        item_lid[r] = lid;
        item_rank[r] = (lid >= 0) ? atomicAdd(&counts[lid], 1) : -1;
      }
    }
    __syncthreads();

    if (tid == 0) {
      int pos_sum = 0;
      int chk_sum = 0;
#pragma unroll
      for (int e = 0; e < kLocalExperts; ++e) {
        exp_offsets[e] = pos_sum;
        chunk_offsets[e] = chk_sum;
        const int c = counts[e];
        pos_sum += c;
        chk_sum += (c + chunk_max_m - 1) / chunk_max_m;
      }
      exp_offsets[kLocalExperts] = pos_sum;
      chunk_offsets[kLocalExperts] = chk_sum;
      num_chunks_out[0] = chk_sum;
      num_chunks_out[1] = pos_sum;
      num_chunks_out[2] = 0;
      num_chunks_out[3] = 0;
    }
    __syncthreads();

    if (tid < kLocalExperts) {
      const int c = counts[tid];
      const int base_pos = exp_offsets[tid];
      const int base_chk = chunk_offsets[tid];
      const int n_chk = chunk_offsets[tid + 1] - base_chk;
      for (int s = 0; s < n_chk; ++s) {
        const int off = s * chunk_max_m;
        const int cnt = min(chunk_max_m, c - off);
        chunk_info[base_chk + s] = make_int4(tid, base_pos + off, cnt, 0);
      }
    }

#pragma unroll
    for (int r = 0; r < 16; ++r) {
      const int idx = tid + r * 256;
      if (idx < numel) {
        const int lid = item_lid[r];
        if (lid >= 0) {
          const int dense_pos = exp_offsets[lid] + item_rank[r];
          slot_dense_pos[idx] = dense_pos;
          sorted_route_ids[dense_pos] = idx;
        } else {
          slot_dense_pos[idx] = -1;
        }
      }
    }
  } else {
    for (int idx = tid; idx < numel; idx += 256) {
      const int gid = topk_ids[idx];
      const uint32_t rel = static_cast<uint32_t>(gid - local_start);
      if (rel < static_cast<uint32_t>(kLocalExperts)) {
        atomicAdd(&counts[rel], 1);
      }
    }
    __syncthreads();
    if (tid == 0) {
      int pos_sum = 0;
      int chk_sum = 0;
      for (int e = 0; e < kLocalExperts; ++e) {
        exp_offsets[e] = pos_sum;
        cursors[e] = pos_sum;
        chunk_offsets[e] = chk_sum;
        const int c = counts[e];
        pos_sum += c;
        chk_sum += (c + chunk_max_m - 1) / chunk_max_m;
      }
      exp_offsets[kLocalExperts] = pos_sum;
      chunk_offsets[kLocalExperts] = chk_sum;
      num_chunks_out[0] = chk_sum;
      num_chunks_out[1] = pos_sum;
      num_chunks_out[2] = 0;
      num_chunks_out[3] = 0;
    }
    __syncthreads();
    if (tid < kLocalExperts) {
      const int c = counts[tid];
      const int base_pos = exp_offsets[tid];
      const int base_chk = chunk_offsets[tid];
      const int n_chk = chunk_offsets[tid + 1] - base_chk;
      for (int s = 0; s < n_chk; ++s) {
        const int off = s * chunk_max_m;
        const int cnt = min(chunk_max_m, c - off);
        chunk_info[base_chk + s] = make_int4(tid, base_pos + off, cnt, 0);
      }
    }
    for (int idx = tid; idx < numel; idx += 256) {
      const int gid = topk_ids[idx];
      const uint32_t rel = static_cast<uint32_t>(gid - local_start);
      if (rel < static_cast<uint32_t>(kLocalExperts)) {
        const int dense_pos = atomicAdd(&cursors[rel], 1);
        slot_dense_pos[idx] = dense_pos;
        sorted_route_ids[dense_pos] = idx;
      } else {
        slot_dense_pos[idx] = -1;
      }
    }
  }
  PDLTriggerSecondary<kUsePDL>();
}

// ============================================================================
// 3. Lock-Free Split-K + 4-Stage Single-Barrier Zero-Drain SM90 WGMMA MoE!
//    Eliminates tail-wave quantization across ALL shapes (T=1..256)!
// ============================================================================
template <bool kIsGated, int kMaxM>
union __align__(1024) WgmmaMoeSmem4 {
  struct {
    uint4 x[4][kMaxM][8];
    uint4 w[4][kMaxM == 8 ? 1 : (kIsGated ? 256 : 128)];
    uint2 sf[4][kMaxM == 8 ? 1 : (kIsGated ? 64 : 32)];
  } pipe;
  struct {
    bf16_t up[kIsGated ? kMaxM : 1][72];
    bf16_t out[kMaxM][72];
  } epi;
  uint4 small_x[kMaxM == 8 ? 8 : 1][8][8];
  float epi_f32[kMaxM][68];  // Bank-conflict-free FP32 staging for Split-K!
};

SGL_DEVICE bf16_t eval_swiglu_bf16(float gate_acc, float gs, bf16_t up_bf16) {
  const float gf = __bfloat162float(__float2bfloat16_rn(gate_acc * gs));
  const float uf = __bfloat162float(up_bf16);
  const float y = (gf / (1.0f + __expf(-gf))) * uf;
  return __float2bfloat16_rn(y);
}

template <bool kIsGated, int kNWgmma, int kMaxM, int kSplitK>
SGL_DEVICE void run_wgmma_tile_splitk(
    WgmmaMoeSmem4<kIsGated, kMaxM>& smem,
    const bf16_t* (&x_ptrs)[4],
    const uint4* w_tile,
    const uint4* sf_tile,
    float gs,
    int start_pos,
    int m_count,
    int n_tile,
    int sk,
    int64_t max_routes,
    bf16_t* c_out,
    float* partial_out) {
  constexpr int kThreads = kIsGated ? 256 : 128;
  constexpr int kSfU4 = kIsGated ? 32 : 16;
  constexpr int kXRowsPerIter = kThreads / 8;
  constexpr int kXIters = (kNWgmma + kXRowsPerIter - 1) / kXRowsPerIter;
  constexpr int kStepsPerSplit = 64 / kSplitK;  // 64, 32, 16, or 8 (all multiples of 4!)
  constexpr int kOuterGroups = kStepsPerSplit / 4;

  const int ks_base = sk * kStepsPerSplit;
  const int tid = threadIdx.x;
  const int wg = tid >> 7;
  const int tid_wg = tid & 127;
  const int w = tid_wg >> 5;
  const int lane = tid_wg & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int sf_idx = wg * 32 + w * 8 + g;

  const int tok_base = tid >> 3;
  const int c_x = tid & 7;
  const int c_swiz = c_x ^ (tok_base & 7);

  auto issue_stage = [&](int st, int ks_local) {
    const int ks = ks_base + ks_local;
    cp_async_cg_16(&smem.pipe.w[st][tid], w_tile + ks * kThreads);
    if (tid < kSfU4) {
      cp_async_ca_16(reinterpret_cast<uint4*>(smem.pipe.sf[st]) + tid, sf_tile + ks * kSfU4);
    }
#pragma unroll
    for (int xi = 0; xi < kXIters; ++xi) {
      const int tok = tok_base + xi * kXRowsPerIter;
      if (tok < kNWgmma) {
        cp_async_cg_16(&smem.pipe.x[st][tok][c_swiz], x_ptrs[xi] + ks * 64);
      }
    }
  };

  if constexpr (kMaxM != 8) {
#pragma unroll
    for (int st = 0; st < 3; ++st) {
      issue_stage(st, st);
      cp_async_commit();
    }
  }

  constexpr int kAccRegs = kNWgmma / 2;
  float d[kAccRegs];
#pragma unroll
  for (int i = 0; i < kAccRegs; ++i) d[i] = 0.0f;

  // With at most two eight-row fragments, each warp can consume its own
  // sixteen weight rows. Load the activation fragments once for four MMAs.
  if constexpr (kNWgmma <= 16) {
    auto accumulate = [&](const uint4 packed, const uint4 scales, const auto& x_stage) {
      uint32_t b_frag[kNWgmma / 8][8];
#pragma unroll
      for (int block = 0; block < kNWgmma / 8; ++block) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          const int row = lane & 7;
          const int vec = (half * 4 + (lane >> 3)) ^ row;
          const uint32_t p = smem_u32addr(&x_stage[block * 8 + row][vec]);
          uint32_t* regs = b_frag[block] + half * 4;
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                       : "=r"(regs[0]), "=r"(regs[1]), "=r"(regs[2]), "=r"(regs[3]) : "r"(p));
        }
      }
#pragma unroll
      for (int kb = 0; kb < 4; ++kb) {
        const uint32_t q = reinterpret_cast<const uint32_t*>(&packed)[kb];
        const uint32_t scale = reinterpret_cast<const uint32_t*>(&scales)[kb];
        uint32_t a[4];
        dequant8_wgmma_bf16pair(q, scale, a);
#pragma unroll
        for (int block = 0; block < kNWgmma / 8; ++block) {
          const uint32_t b0 = b_frag[block][kb * 2];
          const uint32_t b1 = b_frag[block][kb * 2 + 1];
          asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                       "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
              : "+f"(d[4 * block + 0]), "+f"(d[4 * block + 1]), "+f"(d[4 * block + 2]), "+f"(d[4 * block + 3])
              : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
        }
      }
    };
    if constexpr (kMaxM == 8) {
      // Eight-row batches reuse the activation tile across all warps. Load the
      // lane-private weights into registers and synchronize once per group.
      constexpr int kGroup = 8;
      const uint2* sf_src = reinterpret_cast<const uint2*>(sf_tile - tid) + sf_idx;
#pragma unroll 1
      for (int first = 0; first < kStepsPerSplit; first += kGroup) {
        uint4 weights[kGroup];
        uint2 scales[kGroup];
#pragma unroll
        for (int st = 0; st < kGroup; ++st) {
          const int ks = ks_base + first + st;
          weights[st] = __ldg(w_tile + ks * kThreads);
          scales[st] = __ldg(sf_src + ks * (2 * kSfU4));
          if (tok_base < kNWgmma) {
            cp_async_cg_16(&smem.small_x[st][tok_base][c_swiz], x_ptrs[0] + ks * 64);
          }
        }
        cp_async_commit();
        cp_async_wait_group<0>();
        __syncthreads();
#pragma unroll
        for (int st = 0; st < kGroup; ++st) {
          accumulate(weights[st], unpack_sf2_to_bf16x2_x4(scales[st]), smem.small_x[st]);
        }
        __syncthreads();
      }
    } else {
#pragma unroll 1
      for (int ko = 0; ko < kOuterGroups; ++ko) {
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          const int ks = ko * 4 + st;
          cp_async_wait_group<2>();
          __syncthreads();
          const uint4 packed = smem.pipe.w[st][tid];
          const uint4 scales = unpack_sf2_to_bf16x2_x4(smem.pipe.sf[st][sf_idx]);
          if (ks + 3 < kStepsPerSplit) issue_stage((st + 3) & 3, ks + 3);
          cp_async_commit();
          accumulate(packed, scales, smem.pipe.x[st]);
        }
      }
    }
  } else {
#pragma unroll 1
    for (int ko = 0; ko < kOuterGroups; ++ko) {
#pragma unroll
      for (int st = 0; st < 4; ++st) {
        const int step = ko * 4 + st;
        cp_async_wait_group<2>();
        __syncthreads();
        const uint4 packed = smem.pipe.w[st][tid];
        const uint4 scales = unpack_sf2_to_bf16x2_x4(smem.pipe.sf[st][sf_idx]);
        if (step + 3 < kStepsPerSplit) issue_stage((st + 3) & 3, step + 3);
        cp_async_commit();

#pragma unroll
        for (int first = 0; first < 4; first += 2) {
          uint32_t a[2][4];
#pragma unroll
          for (int kb = 0; kb < 2; ++kb) {
            const uint32_t q = reinterpret_cast<const uint32_t*>(&packed)[first + kb];
            const uint32_t scale = reinterpret_cast<const uint32_t*>(&scales)[first + kb];
            dequant8_wgmma_bf16pair(q, scale, a[kb]);
          }
          wgmma_fence();
#pragma unroll
          for (int kb = 0; kb < 2; ++kb) {
            const auto desc = make_smem_desc_swizzle128(&smem.pipe.x[st][0][2 * (first + kb)]);
            wgmma_m64nNk16_bf16<kNWgmma>(d, a[kb], desc);
          }
          wgmma_commit();
          wgmma_wait<0>();
          // Keep both A fragments live until the warpgroup has consumed them.
#pragma unroll
          for (int kb = 0; kb < 2; ++kb) {
            asm volatile("" : "+r"(a[kb][0]), "+r"(a[kb][1]), "+r"(a[kb][2]), "+r"(a[kb][3]));
          }
        }
      }
    }
  }
  cp_async_wait_group<0>();
  __syncthreads();

  const int r0 = w * 16 + g;
  const int r1 = r0 + 8;
  constexpr int kNumBlks = kNWgmma / 8;

  if constexpr (kSplitK == 1) {
    if constexpr (kIsGated) {
      if (wg == 1) {
#pragma unroll
        for (int blk = 0; blk < kNumBlks; ++blk) {
          const int tok0 = blk * 8 + 2 * t + 0;
          const int tok1 = blk * 8 + 2 * t + 1;
          if (tok0 < m_count) {
            smem.epi.up[tok0][r0] = __float2bfloat16_rn(d[blk * 4 + 0] * gs);
            smem.epi.up[tok0][r1] = __float2bfloat16_rn(d[blk * 4 + 2] * gs);
          }
          if (tok1 < m_count) {
            smem.epi.up[tok1][r0] = __float2bfloat16_rn(d[blk * 4 + 1] * gs);
            smem.epi.up[tok1][r1] = __float2bfloat16_rn(d[blk * 4 + 3] * gs);
          }
        }
      }
      __syncthreads();

      if (wg == 0) {
#pragma unroll
        for (int blk = 0; blk < kNumBlks; ++blk) {
          const int tok0 = blk * 8 + 2 * t + 0;
          const int tok1 = blk * 8 + 2 * t + 1;
          if (tok0 < m_count) {
            smem.epi.out[tok0][r0] = eval_swiglu_bf16(d[blk * 4 + 0], gs, smem.epi.up[tok0][r0]);
            smem.epi.out[tok0][r1] = eval_swiglu_bf16(d[blk * 4 + 2], gs, smem.epi.up[tok0][r1]);
          }
          if (tok1 < m_count) {
            smem.epi.out[tok1][r0] = eval_swiglu_bf16(d[blk * 4 + 1], gs, smem.epi.up[tok1][r0]);
            smem.epi.out[tok1][r1] = eval_swiglu_bf16(d[blk * 4 + 3], gs, smem.epi.up[tok1][r1]);
          }
        }
      }
      __syncthreads();

      for (int idx = tid; idx < m_count * 8; idx += 256) {
        const int tok = idx >> 3;
        const int c = idx & 7;
        *reinterpret_cast<uint4*>(
            c_out + static_cast<int64_t>(start_pos + tok) * 4096 + n_tile * 64 + c * 8) =
            *reinterpret_cast<const uint4*>(&smem.epi.out[tok][c * 8]);
      }
      __syncthreads();
    } else {
#pragma unroll
      for (int blk = 0; blk < kNumBlks; ++blk) {
        const int tok0 = blk * 8 + 2 * t + 0;
        const int tok1 = blk * 8 + 2 * t + 1;
        if (tok0 < m_count) {
          smem.epi.out[tok0][r0] = __float2bfloat16_rn(d[blk * 4 + 0] * gs);
          smem.epi.out[tok0][r1] = __float2bfloat16_rn(d[blk * 4 + 2] * gs);
        }
        if (tok1 < m_count) {
          smem.epi.out[tok1][r0] = __float2bfloat16_rn(d[blk * 4 + 1] * gs);
          smem.epi.out[tok1][r1] = __float2bfloat16_rn(d[blk * 4 + 3] * gs);
        }
      }
      __syncthreads();

      for (int idx = tid; idx < m_count * 8; idx += 128) {
        const int tok = idx >> 3;
        const int c = idx & 7;
        *reinterpret_cast<uint4*>(
            c_out + static_cast<int64_t>(start_pos + tok) * 4096 + n_tile * 64 + c * 8) =
            *reinterpret_cast<const uint4*>(&smem.epi.out[tok][c * 8]);
      }
      __syncthreads();
    }
  } else if constexpr (kMaxM <= 16 && kSplitK == 2) {
    // Two CTAs each own half of K. Store their FP32 partials in cluster shared
    // memory, then finish SwiGLU or round the down projection once per output pair.
    const auto cluster = cooperative_groups::this_cluster();
    constexpr int kStride = 68;
    float* partial = reinterpret_cast<float*>(&smem);
    static_assert(sizeof(smem) >= (kIsGated ? 2 : 1) * kNWgmma * kStride * sizeof(float));
#pragma unroll
    for (int blk = 0; blk < kNumBlks; ++blk) {
      float* row = partial + (wg * kNWgmma + blk * 8 + 2 * t) * kStride;
      row[r0] = d[blk * 4] * gs;
      row[kStride + r0] = d[blk * 4 + 1] * gs;
      row[r1] = d[blk * 4 + 2] * gs;
      row[kStride + r1] = d[blk * 4 + 3] * gs;
    }
    cluster.sync();
    const int first_pair = ((tid >> 5) * kSplitK + sk) * 32 + lane;
    for (int pair = first_pair; pair < m_count * 32; pair += kThreads * kSplitK) {
      const int tok = pair >> 5;
      const int col = (pair & 31) * 2;
      float2 sums{}, up{};
#pragma unroll
      for (int peer = 0; peer < kSplitK; ++peer) {
        const float* row = cluster.map_shared_rank(partial, peer) + tok * kStride + col;
        const float2 v = *reinterpret_cast<const float2*>(row);
        sums.x += v.x;
        sums.y += v.y;
        if constexpr (kIsGated) {
          const float2 u = *reinterpret_cast<const float2*>(row + kNWgmma * kStride);
          up.x += u.x;
          up.y += u.y;
        }
      }
      nv_bfloat162 result;
      if constexpr (kIsGated) {
        result = __halves2bfloat162(
            eval_swiglu_bf16(sums.x, 1.f, __float2bfloat16_rn(up.x)),
            eval_swiglu_bf16(sums.y, 1.f, __float2bfloat16_rn(up.y)));
      } else {
        result = __float22bfloat162_rn(sums);
      }
      bf16_t* row = c_out + static_cast<int64_t>(start_pos + tok) * 4096 + n_tile * 64;
      *reinterpret_cast<nv_bfloat162*>(row + col) = result;
    }
    // A peer can still be reading our tile when our own lanes finish writing.
    cluster.sync();
  } else {
    // Split-K > 1: coalesced L2-resident FP32 partial write (zero locks, zero memset!)
    if constexpr (kIsGated) {
      for (int pass = 0; pass < 2; ++pass) {
        if (wg == pass) {
#pragma unroll
          for (int blk = 0; blk < kNumBlks; ++blk) {
            const int tok0 = blk * 8 + 2 * t + 0;
            const int tok1 = blk * 8 + 2 * t + 1;
            if (tok0 < m_count) {
              smem.epi_f32[tok0][r0] = d[blk * 4 + 0] * gs;
              smem.epi_f32[tok0][r1] = d[blk * 4 + 2] * gs;
            }
            if (tok1 < m_count) {
              smem.epi_f32[tok1][r0] = d[blk * 4 + 1] * gs;
              smem.epi_f32[tok1][r1] = d[blk * 4 + 3] * gs;
            }
          }
        }
        __syncthreads();

        const int col_base = pass * 4096 + n_tile * 64;
        float* sk_base = partial_out + (static_cast<int64_t>(sk) * max_routes + start_pos) * 8192 + col_base;
        for (int idx = tid; idx < m_count * 16; idx += 256) {
          const int tok = idx >> 4;
          const int c = idx & 15;
          *reinterpret_cast<float4*>(sk_base + static_cast<int64_t>(tok) * 8192 + c * 4) =
              *reinterpret_cast<const float4*>(&smem.epi_f32[tok][c * 4]);
        }
        __syncthreads();
      }
    } else {
#pragma unroll
      for (int blk = 0; blk < kNumBlks; ++blk) {
        const int tok0 = blk * 8 + 2 * t + 0;
        const int tok1 = blk * 8 + 2 * t + 1;
        if (tok0 < m_count) {
          smem.epi_f32[tok0][r0] = d[blk * 4 + 0] * gs;
          smem.epi_f32[tok0][r1] = d[blk * 4 + 2] * gs;
        }
        if (tok1 < m_count) {
          smem.epi_f32[tok1][r0] = d[blk * 4 + 1] * gs;
          smem.epi_f32[tok1][r1] = d[blk * 4 + 3] * gs;
        }
      }
      __syncthreads();

      float* sk_base = partial_out + (static_cast<int64_t>(sk) * max_routes + start_pos) * 4096 + n_tile * 64;
      for (int idx = tid; idx < m_count * 16; idx += 128) {
        const int tok = idx >> 4;
        const int c = idx & 15;
        *reinterpret_cast<float4*>(sk_base + static_cast<int64_t>(tok) * 4096 + c * 4) =
            *reinterpret_cast<const float4*>(&smem.epi_f32[tok][c * 4]);
      }
      __syncthreads();
    }
  }
}

// ============================================================================
// 3b. Dedicated Zero-Barrier 8KB Smem-X Coalesced GEMV for chunk_max_m == 1 (T=1)!
// ============================================================================
struct __align__(128) GemvMoeSmem {
  nv_bfloat162 sx[2048];
  float s_up[64];
};

template <bool kIsGated, int kSplitK, bool kUsePDL>
__global__ void __launch_bounds__(kIsGated ? 256 : 128, kIsGated ? 6 : 8) nvfp4_gemv_moe_kernel(
    const bf16_t* __restrict__ x,
    const uint4* __restrict__ w_packed,
    const uint2* __restrict__ sf_packed,
    const float* __restrict__ w_gs,
    const int32_t* __restrict__ sorted_route_ids,
    const int4* __restrict__ chunk_info,
    int32_t* __restrict__ num_chunks_ptr,
    int64_t max_routes,
    bf16_t* __restrict__ c_out,
    float* __restrict__ partial_out) {
  __shared__ GemvMoeSmem smem;
  __shared__ int s_next_tile;

  PDLWaitPrimary<kUsePDL>();
  const int num_chunks = num_chunks_ptr[0];
  if (num_chunks <= 0) {
    PDLTriggerSecondary<kUsePDL>();
    return;
  }

  constexpr int kThreads = kIsGated ? 256 : 128;
  constexpr int kSfElems = kIsGated ? 64 : 32;
  constexpr int kStepsPerSplit = 64 / kSplitK;
  const int total_tiles = num_chunks * 64 * kSplitK;

  const int tid = threadIdx.x;
  const int wg = tid >> 7;
  const int tid_wg = tid & 127;
  const int w = tid_wg >> 5;
  const int lane = tid_wg & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int sf_idx = wg * 32 + w * 8 + g;
  const int r0 = w * 16 + g;
  const int r1 = r0 + 8;

  int cur_src_row = -1;
  int tile = static_cast<int>(blockIdx.x);
  while (tile < total_tiles) {
    const int n_tile = tile & 63;
    const int tmp = tile >> 6;
    const int sk = (kSplitK == 1) ? 0 : (tmp & (kSplitK - 1));
    const int chunk_id = (kSplitK == 1) ? tmp : (tmp / kSplitK);
    const int4 cinfo = chunk_info[chunk_id];
    const int expert = cinfo.x;
    const int start_pos = cinfo.y;
    const float gs = __ldg(w_gs + expert);

    const int src_row = kIsGated ? (sorted_route_ids[start_pos] >> 3) : start_pos;
    if (src_row != cur_src_row) {
      __syncthreads();
      const uint4* x_row = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(src_row) * 4096);
#pragma unroll
      for (int idx = tid; idx < 512; idx += kThreads) {
        reinterpret_cast<uint4*>(smem.sx)[idx] = __ldg(x_row + idx);
      }
      __syncthreads();
      cur_src_row = src_row;
    }

    const int64_t tile_base = (static_cast<int64_t>(expert) * 64 + n_tile) * 64;
    const uint4* w_ptr = w_packed + tile_base * kThreads + tid;
    const uint2* sf_ptr = sf_packed + tile_base * kSfElems + sf_idx;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    const int ks_base = sk * kStepsPerSplit;

#pragma unroll 2
    for (int ks_l = 0; ks_l < kStepsPerSplit; ++ks_l) {
      const int ks = ks_base + ks_l;
      const uint4 w4 = __ldcs(w_ptr + ks * kThreads);
      uint2 sf2;
      if (t == 0) {
        sf2 = __ldcs(sf_ptr + ks * kSfElems);
      }
      sf2.x = __shfl_sync(0xffffffffu, sf2.x, lane & ~3);
      sf2.y = __shfl_sync(0xffffffffu, sf2.y, lane & ~3);

      const uint4 sf4 = unpack_sf2_to_bf16x2_x4(sf2);
      auto dot_kb = [&](int kb, uint32_t qw, uint32_t sp_bits) {
        uint32_t a[4];
        dequant8_wgmma_bf16pair(qw, sp_bits, a);
        const int sx_idx = ((ks * 64 + kb * 16) >> 1) + t;
        const float2 xf0 = __bfloat1622float2(smem.sx[sx_idx]);
        const float2 xf1 = __bfloat1622float2(smem.sx[sx_idx + 4]);
        const float2 af0 = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162*>(&a[0]));
        const float2 af1 = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162*>(&a[1]));
        const float2 af2 = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162*>(&a[2]));
        const float2 af3 = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162*>(&a[3]));
        acc0 = fmaf(af0.x, xf0.x, fmaf(af0.y, xf0.y, fmaf(af2.x, xf1.x, fmaf(af2.y, xf1.y, acc0))));
        acc1 = fmaf(af1.x, xf0.x, fmaf(af1.y, xf0.y, fmaf(af3.x, xf1.x, fmaf(af3.y, xf1.y, acc1))));
      };
      dot_kb(0, w4.x, sf4.x);
      dot_kb(1, w4.y, sf4.y);
      dot_kb(2, w4.z, sf4.z);
      dot_kb(3, w4.w, sf4.w);
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1);
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    acc0 *= gs;
    acc1 *= gs;

    if constexpr (kSplitK == 1) {
      if constexpr (kIsGated) {
        if (wg == 1 && t == 0) {
          smem.s_up[r0] = acc0;
          smem.s_up[r1] = acc1;
        }
        __syncthreads();
        if (wg == 0 && t == 0) {
          c_out[static_cast<int64_t>(start_pos) * 4096 + n_tile * 64 + r0] =
              eval_swiglu_bf16(acc0, 1.0f, __float2bfloat16_rn(smem.s_up[r0]));
          c_out[static_cast<int64_t>(start_pos) * 4096 + n_tile * 64 + r1] =
              eval_swiglu_bf16(acc1, 1.0f, __float2bfloat16_rn(smem.s_up[r1]));
        }
      } else {
        if (t == 0) {
          c_out[static_cast<int64_t>(start_pos) * 4096 + n_tile * 64 + r0] = __float2bfloat16_rn(acc0);
          c_out[static_cast<int64_t>(start_pos) * 4096 + n_tile * 64 + r1] = __float2bfloat16_rn(acc1);
        }
      }
    } else {
      if (t == 0) {
        constexpr int kStride = kIsGated ? 8192 : 4096;
        const int col_off = (kIsGated && wg == 1 ? 4096 : 0) + n_tile * 64;
        float* dst = partial_out + (static_cast<int64_t>(sk) * max_routes + start_pos) * kStride + col_off;
        dst[r0] = acc0;
        dst[r1] = acc1;
      }
    }

    if (static_cast<int>(gridDim.x) >= total_tiles) break;
    if (tid == 0) {
      s_next_tile = static_cast<int>(gridDim.x) + atomicAdd(&num_chunks_ptr[kIsGated ? 2 : 3], 1);
    }
    __syncthreads();
    tile = s_next_tile;
  }

  PDLTriggerSecondary<kUsePDL>();
}

template <bool kIsGated, int kMaxM, int kSplitK, int kMinBlocks, bool kUseDynSmem, bool kUsePDL>
__global__ void __launch_bounds__(kIsGated ? 256 : 128, kMinBlocks) nvfp4_wgmma_moe_kernel(
    const bf16_t* __restrict__ x,
    const uint4* __restrict__ w_packed,
    const uint2* __restrict__ sf_packed,
    const float* __restrict__ w_gs,
    const int32_t* __restrict__ sorted_route_ids,
    const int4* __restrict__ chunk_info,
    int32_t* __restrict__ num_chunks_ptr,
    int64_t max_routes,
    bf16_t* __restrict__ c_out,
    float* __restrict__ partial_out) {
  extern __shared__ __align__(1024) uint8_t dyn_smem[];
  __shared__ __align__(1024) WgmmaMoeSmem4<kIsGated, kUseDynSmem ? 1 : kMaxM> static_smem;
  auto& smem = kUseDynSmem
      ? *reinterpret_cast<WgmmaMoeSmem4<kIsGated, kMaxM>*>(dyn_smem)
      : *reinterpret_cast<WgmmaMoeSmem4<kIsGated, kMaxM>*>(&static_smem);

  PDLWaitPrimary<kUsePDL>();
  const int num_chunks = num_chunks_ptr[0];
  if (num_chunks <= 0) {
    PDLTriggerSecondary<kUsePDL>();
    return;
  }

  constexpr int kNTiles = 64;
  constexpr int kThreads = kIsGated ? 256 : 128;
  constexpr int kSfElems = kIsGated ? 64 : 32;
  constexpr int kXRowsPerIter = kThreads / 8;
  constexpr int kMaxXIters = (kMaxM + kXRowsPerIter - 1) / kXRowsPerIter;

  const int total_tiles = num_chunks * kNTiles * kSplitK;
  const int tid = threadIdx.x;
  const int tok_base = tid >> 3;
  const int c_x = tid & 7;

  for (int tile = static_cast<int>(blockIdx.x); tile < total_tiles; tile += static_cast<int>(gridDim.x)) {
    constexpr bool clustered = kMaxM <= 16 && kSplitK == 2;
    const int n_tile = clustered ? ((tile / kSplitK) & 63) : (tile & 63);
    const int sk = clustered ? (tile % kSplitK) : ((tile >> 6) % kSplitK);
    const int chunk_id = tile / (64 * kSplitK);
    const int4 cinfo = chunk_info[chunk_id];
    const int expert = cinfo.x;
    const int start_pos = cinfo.y;
    const int m_count = cinfo.z;
    const float gs = __ldg(w_gs + expert);

    const int64_t tile_base = (static_cast<int64_t>(expert) * kNTiles + n_tile) * 64;
    const uint4* w_tile = w_packed + tile_base * kThreads + tid;
    const uint4* sf_tile = reinterpret_cast<const uint4*>(sf_packed + tile_base * kSfElems) + tid;

    const bf16_t* x_ptrs[4] = {nullptr, nullptr, nullptr, nullptr};
#pragma unroll
    for (int xi = 0; xi < kMaxXIters; ++xi) {
      const int tok = tok_base + xi * kXRowsPerIter;
      if (tok < kMaxM) {
        const int clamped = (tok < m_count) ? tok : 0;
        if constexpr (kIsGated) {
          const int route_id = sorted_route_ids[start_pos + clamped];
          x_ptrs[xi] = x + static_cast<int64_t>(route_id >> 3) * 4096 + c_x * 8;
        } else {
          x_ptrs[xi] = x + static_cast<int64_t>(start_pos + clamped) * 4096 + c_x * 8;
        }
      }
    }

    if (m_count <= 8 || kMaxM == 8) {
      run_wgmma_tile_splitk<kIsGated, 8, kMaxM, kSplitK>(
          smem, x_ptrs, w_tile, sf_tile, gs, start_pos, m_count, n_tile, sk, max_routes, c_out, partial_out);
    } else if constexpr (kMaxM >= 16) {
      if (m_count <= 16 || kMaxM == 16) {
        run_wgmma_tile_splitk<kIsGated, 16, kMaxM, kSplitK>(
            smem, x_ptrs, w_tile, sf_tile, gs, start_pos, m_count, n_tile, sk, max_routes, c_out, partial_out);
      } else if constexpr (kMaxM >= 32) {
        if (m_count <= 24) {
          run_wgmma_tile_splitk<kIsGated, 24, kMaxM, kSplitK>(
              smem, x_ptrs, w_tile, sf_tile, gs, start_pos, m_count, n_tile, sk, max_routes, c_out, partial_out);
        } else if (m_count <= 32 || kMaxM == 32) {
          run_wgmma_tile_splitk<kIsGated, 32, kMaxM, kSplitK>(
              smem, x_ptrs, w_tile, sf_tile, gs, start_pos, m_count, n_tile, sk, max_routes, c_out, partial_out);
        } else if constexpr (kMaxM == 64) {
          if (m_count <= 48) {
            run_wgmma_tile_splitk<kIsGated, 48, kMaxM, kSplitK>(
                smem, x_ptrs, w_tile, sf_tile, gs, start_pos, m_count, n_tile, sk, max_routes, c_out, partial_out);
          } else {
            run_wgmma_tile_splitk<kIsGated, 64, kMaxM, kSplitK>(
                smem, x_ptrs, w_tile, sf_tile, gs, start_pos, m_count, n_tile, sk, max_routes, c_out, partial_out);
          }
        }
      }
    }
  }

  PDLTriggerSecondary<kUsePDL>();
}

// ============================================================================
// 4. L2-Resident GEMM1 Split-K Combine + SwiGLU Kernel
// ============================================================================
template <int kSplitK, bool kUsePDL>
__global__ void __launch_bounds__(256) swiglu_reduce_splitk_kernel(
    const float* __restrict__ partial_w13,
    const int32_t* __restrict__ num_chunks_ptr,
    int64_t max_routes,
    bf16_t* __restrict__ inter_out) {
  PDLWaitPrimary<kUsePDL>();
  const int total_routes = num_chunks_ptr[1];
  const int tid = threadIdx.x;
  const int col_base = (blockIdx.x & 1) * 2048 + tid * 8;  // 2 CTAs per row -> 4096 cols!

  for (int r = static_cast<int>(blockIdx.x >> 1); r < total_routes; r += static_cast<int>(gridDim.x >> 1)) {
    float4 g0 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 g1 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 u0 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 u1 = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int sk = 0; sk < kSplitK; ++sk) {
      const float* row_ptr = partial_w13 + (static_cast<int64_t>(sk) * max_routes + r) * 8192;
      const float4 pg0 = *reinterpret_cast<const float4*>(row_ptr + col_base);
      const float4 pg1 = *reinterpret_cast<const float4*>(row_ptr + col_base + 4);
      const float4 pu0 = *reinterpret_cast<const float4*>(row_ptr + 4096 + col_base);
      const float4 pu1 = *reinterpret_cast<const float4*>(row_ptr + 4096 + col_base + 4);
      g0.x += pg0.x; g0.y += pg0.y; g0.z += pg0.z; g0.w += pg0.w;
      g1.x += pg1.x; g1.y += pg1.y; g1.z += pg1.z; g1.w += pg1.w;
      u0.x += pu0.x; u0.y += pu0.y; u0.z += pu0.z; u0.w += pu0.w;
      u1.x += pu1.x; u1.y += pu1.y; u1.z += pu1.z; u1.w += pu1.w;
    }
    auto swiglu1 = [](float gv, float uv) -> bf16_t {
      const float gf = __bfloat162float(__float2bfloat16_rn(gv));
      const float uf = __bfloat162float(__float2bfloat16_rn(uv));
      return __float2bfloat16_rn((gf / (1.0f + __expf(-gf))) * uf);
    };
    bf16_t out8[8] = {
        swiglu1(g0.x, u0.x), swiglu1(g0.y, u0.y), swiglu1(g0.z, u0.z), swiglu1(g0.w, u0.w),
        swiglu1(g1.x, u1.x), swiglu1(g1.y, u1.y), swiglu1(g1.z, u1.z), swiglu1(g1.w, u1.w)};
    *reinterpret_cast<uint4*>(inter_out + static_cast<int64_t>(r) * 4096 + col_base) =
        *reinterpret_cast<const uint4*>(out8);
  }
  PDLTriggerSecondary<kUsePDL>();
}

// ============================================================================
// 5. Fused GEMM2 Split-K Sum + Post-Expert Weight-First RMSNorm + Top-8 Sum!
// ============================================================================
template <int kHidden, int kTopK, int kSplitK2>
SGL_DEVICE uint4 post_expert_vector(
    const bf16_t* __restrict__ dense_expert_out, const float* __restrict__ partial_w2,
    int64_t max_routes, const float* __restrict__ topk_weights, const bf16_t* __restrict__ norm_weight,
    const int32_t* __restrict__ slot_dense_pos, int tok, float eps, float* smem) {
  static_assert(kHidden == 4096 && kTopK == 8);
  // The eight lanes that own routing slots read them together. Each warp
  // broadcasts its selected local expert and routing weight as a pair.
  const int lane = threadIdx.x & 31;
  const int slot = tok * kTopK + lane;
  const int lane_pos = lane < kTopK ? __ldg(slot_dense_pos + slot) : -1;
  const float lane_weight = lane < kTopK ? __ldg(topk_weights + slot) : 0.0f;
  uint32_t active_mask = __ballot_sync(0xffffffffu, lane_pos >= 0);


  const int col = threadIdx.x * 8;
  if (active_mask == 0u) return make_uint4(0, 0, 0, 0);

  const uint4 w_u4 = __ldg(reinterpret_cast<const uint4*>(norm_weight + col));
  const bf16x2_t* wp = reinterpret_cast<const bf16x2_t*>(&w_u4);
  fp32x2_t wf[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) wf[i] = __bfloat1622float2(wp[i]);


  fp32x2_t acc[4] = {{0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}};

  while (active_mask != 0u) {
    const int k = __ffs(active_mask) - 1;
    active_mask &= (active_mask - 1u);
    const int row_index = __shfl_sync(0xffffffffu, lane_pos, k);
    const float weight = __shfl_sync(0xffffffffu, lane_weight, k);

    fp32x2_t yf[4];
    if constexpr (kSplitK2 == 1) {
      const bf16_t* y_row = dense_expert_out + static_cast<int64_t>(row_index) * kHidden;
      const uint4 y_u4 = *reinterpret_cast<const uint4*>(y_row + col);
      const bf16x2_t* yp = reinterpret_cast<const bf16x2_t*>(&y_u4);
#pragma unroll
      for (int i = 0; i < 4; ++i) yf[i] = __bfloat1622float2(yp[i]);
    } else {
      float4 s0 = make_float4(0.f, 0.f, 0.f, 0.f);
      float4 s1 = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int sk = 0; sk < kSplitK2; ++sk) {
        const float* p_row = partial_w2 + (static_cast<int64_t>(sk) * max_routes + row_index) * kHidden + col;
        const float4 p0 = *reinterpret_cast<const float4*>(p_row);
        const float4 p1 = *reinterpret_cast<const float4*>(p_row + 4);
        s0.x += p0.x; s0.y += p0.y; s0.z += p0.z; s0.w += p0.w;
        s1.x += p1.x; s1.y += p1.y; s1.z += p1.z; s1.w += p1.w;
      }
      yf[0] = __bfloat1622float2(__float22bfloat162_rn(make_float2(s0.x, s0.y)));
      yf[1] = __bfloat1622float2(__float22bfloat162_rn(make_float2(s0.z, s0.w)));
      yf[2] = __bfloat1622float2(__float22bfloat162_rn(make_float2(s1.x, s1.y)));
      yf[3] = __bfloat1622float2(__float22bfloat162_rn(make_float2(s1.z, s1.w)));
    }

    fp32x2_t scaled[4];
    float sum_sq = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      scaled[i].x = yf[i].x * wf[i].x;
      scaled[i].y = yf[i].y * wf[i].y;
      sum_sq = fmaf(scaled[i].x, scaled[i].x, sum_sq);
      sum_sq = fmaf(scaled[i].y, scaled[i].y, sum_sq);
    }
    // reduce_sum returns without a trailing barrier. Give each routing slot
    // its own warp partials so the next expert cannot overwrite outstanding reads.
    sum_sq = cta::reduce_sum<512>(sum_sq, smem + k * (512 / 32));
    const float scale = rsqrtf(sum_sq * (1.0f / static_cast<float>(kHidden)) + eps) * weight;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      acc[i].x = fmaf(scaled[i].x, scale, acc[i].x);
      acc[i].y = fmaf(scaled[i].y, scale, acc[i].y);
    }
  }

  bf16x2_t res[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) res[i] = __float22bfloat162_rn(acc[i]);
  return *reinterpret_cast<const uint4*>(res);
}

template <int kHidden, int kTopK, int kSplitK2, bool kUsePDL>
__global__ void __launch_bounds__(512) post_expert_norm_sum_dense_kernel(
    const bf16_t* __restrict__ dense_expert_out,
    const float* __restrict__ partial_w2,
    int64_t max_routes,
    const float* __restrict__ topk_weights,
    const bf16_t* __restrict__ norm_weight,
    const int32_t* __restrict__ slot_dense_pos,
    bf16_t* __restrict__ out,
    int num_tokens,
    float eps) {
  const int tok = blockIdx.x;
  if (tok >= num_tokens) return;
  __shared__ float smem[8 * (512 / 32)];
  PDLWaitPrimary<kUsePDL>();
  const auto value = post_expert_vector<kHidden, kTopK, kSplitK2>(
      dense_expert_out, partial_w2, max_routes, topk_weights, norm_weight, slot_dense_pos, tok, eps, smem);
  PDLTriggerSecondary<kUsePDL>();
  reinterpret_cast<uint4*>(out)[tok * 512 + threadIdx.x] = value;
}

struct ExpertPushPlane {
  uint8_t* multicast;
  uint8_t* local;
  distributed::Counter* counters;
  uint32_t phase_bytes;
  uint32_t slot_bytes;
  uint32_t rank;
  uint32_t num_counters;
};

// Each CTA publishes all its token rows before polling its rank-local slots.
// This lets other ranks work on later rows while a slow expert finishes.
template <int kWorld, int kSplitK2, bool kUsePDL>
__global__ void __launch_bounds__(512) post_expert_all_reduce_kernel(
    ExpertPushPlane push, const bf16_t* dense, const float* partial, int64_t max_routes,
    const float* scores, const bf16_t* weight, const int32_t* slots, bf16_t* out, int tokens, float eps) {
  using Marker = distributed::LamportTrait<bf16_t, 8, 4>;
  constexpr int kVectorsPerToken = 512;
  __shared__ float smem[8 * (512 / 32)];
  const uint32_t block = blockIdx.x;
  const uint32_t lane = threadIdx.x;
  const uint32_t work_blocks = gridDim.x - 1;
  PDLWaitPrimary<kUsePDL>();
  const uint32_t phase = push.counters[block].get() & 1;
  if (block == work_blocks) {
    // Other collectives on this plane may have a larger grid on the next use.
    for (uint32_t i = block + lane; i < push.num_counters; i += blockDim.x) {
      push.counters[i].set(phase ^ 1);
    }
    PDLTriggerSecondary<kUsePDL>();
    return;
  }

  const auto epoch = phase * push.phase_bytes;
  auto* send = push.multicast + epoch + push.rank * push.slot_bytes;
  auto* receive = push.local + epoch;
  for (int tok = block; tok < tokens; tok += work_blocks) {
    uint4 value = post_expert_vector<4096, 8, kSplitK2>(
        dense, partial, max_routes, scores, weight, slots, tok, eps, smem);
    Marker::clear_pos_zero(&value);
    ptx::st_multimem_16B(value, send, tok * kVectorsPerToken + lane);
    __syncthreads();
  }
  for (int tok = block; tok < tokens; tok += work_blocks) {
    const int vec = tok * kVectorsPerToken + lane;
    uint4 values[kWorld];
    bool pending;
    do {
      pending = false;
#pragma unroll
      for (int r = 0; r < kWorld; ++r) {
        ptx::ld_relaxed_16B(values[r], receive + r * push.slot_bytes, vec);
      }
#pragma unroll
      for (int r = 0; r < kWorld; ++r) pending |= Marker::has_pos_zero(&values[r]);
    } while (pending);

    fp32x2_t sums[4] = {};
#pragma unroll
    for (int r = 0; r < kWorld; ++r) {
      const auto* packed = reinterpret_cast<const bf16x2_t*>(&values[r]);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const auto pair = __bfloat1622float2(packed[j]);
        sums[j].x += pair.x;
        sums[j].y += pair.y;
      }
      ptx::st_global_16B(make_uint4(0, 0, 0, 0), receive + r * push.slot_bytes, vec);
    }
    bf16x2_t reduced[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) reduced[j] = __float22bfloat162_rn(sums[j]);
    reinterpret_cast<uint4*>(out)[vec] = *reinterpret_cast<const uint4*>(reduced);
  }
  __syncthreads();
  if (lane == 0) push.counters[block].set(phase ^ 1);
  PDLTriggerSecondary<kUsePDL>();
}

}  // namespace muse_hopper_moe

template <bool kUsePDL>
struct MuseHopperNvfp4MoeOps {
  using TensorView = tvm::ffi::TensorView;

  static void repack_nvfp4_hopper(
      TensorView w_raw, TensorView sf_raw, TensorView w_out, TensorView sf_out, bool is_gated) {
    using namespace host;
    const int num_experts = static_cast<int>(w_raw.size(0));
    const dim3 grid(64, 64, num_experts);
    auto dev = w_raw.device();
    if (is_gated) {
      LaunchKernel(grid, 256, dev)(
          muse_hopper_moe::repack_nvfp4_hopper_kernel<true>,
          static_cast<const uint8_t*>(w_raw.data_ptr()),
          static_cast<const uint8_t*>(sf_raw.data_ptr()),
          static_cast<uint4*>(w_out.data_ptr()),
          static_cast<uint2*>(sf_out.data_ptr()));
    } else {
      LaunchKernel(grid, 128, dev)(
          muse_hopper_moe::repack_nvfp4_hopper_kernel<false>,
          static_cast<const uint8_t*>(w_raw.data_ptr()),
          static_cast<const uint8_t*>(sf_raw.data_ptr()),
          static_cast<uint4*>(w_out.data_ptr()),
          static_cast<uint2*>(sf_out.data_ptr()));
    }
  }

  static void moe_build_chunks_local32(
      TensorView topk_ids,
      TensorView local_start,
      TensorView slot_dense_pos,
      TensorView sorted_route_ids,
      TensorView chunk_info,
      TensorView num_chunks_out,
      int64_t chunk_max_m) {
    using namespace host;
    const int numel = static_cast<int>(topk_ids.numel());
    LaunchKernel(1, 256, topk_ids.device()).enable_pdl(kUsePDL)(
        muse_hopper_moe::moe_build_chunks_local32_kernel<32, kUsePDL>,
        static_cast<const int32_t*>(topk_ids.data_ptr()),
        static_cast<const int32_t*>(local_start.data_ptr()),
        static_cast<int32_t*>(slot_dense_pos.data_ptr()),
        static_cast<int32_t*>(sorted_route_ids.data_ptr()),
        static_cast<int4*>(chunk_info.data_ptr()),
        static_cast<int32_t*>(num_chunks_out.data_ptr()),
        numel,
        static_cast<int>(chunk_max_m));
  }

  static void nvfp4_moe_forward(
      TensorView x,
      TensorView w13_packed,
      TensorView sf13_packed,
      TensorView w13_gs,
      TensorView w2_packed,
      TensorView sf2_packed,
      TensorView w2_gs,
      TensorView slot_dense_pos,
      TensorView sorted_route_ids,
      TensorView chunk_info,
      TensorView num_chunks,
      TensorView topk_weights,
      TensorView post_expert_w,
      TensorView inter_buf,
      TensorView dense_exp_out,
      TensorView partial_f32,
      TensorView out,
      int64_t chunk_max_m,
      int64_t split_k1,
      int64_t split_k2,
      int64_t num_sms,
      double post_eps,
      std::optional<host::distributed::CommunicatorRef> reduce_comm) {
    using namespace host;
    const int num_tokens = static_cast<int>(x.size(0));
    if (num_tokens == 0) return;
    const int64_t max_routes = static_cast<int64_t>(num_tokens) * 8;
    const int max_chunks = std::min<int>(static_cast<int>(chunk_info.size(0)), static_cast<int>(max_routes));
    auto dev = x.device();

    auto finalize = [&]<int kSK2>() {
      if (reduce_comm.has_value()) {
        const auto& p = reduce_comm->get()->get_push_obj();
        CHECK_HOST((p.world_size == 4 || p.world_size == 8) && p.mc_workspace != nullptr &&
                   p.num_blocks >= 2 && int64_t(num_tokens) * 8192 <= p.slot_bytes);
        const muse_hopper_moe::ExpertPushPlane push{
            p.mc_workspace, p.workspaces[p.rank], p.counter, uint32_t(p.slot_bytes * p.world_size),
            uint32_t(p.slot_bytes), uint32_t(p.rank), uint32_t(p.num_blocks)};
        const auto kernel = p.world_size == 4 ? muse_hopper_moe::post_expert_all_reduce_kernel<4, kSK2, kUsePDL>
                                               : muse_hopper_moe::post_expert_all_reduce_kernel<8, kSK2, kUsePDL>;
        const int blocks = std::min<int>(num_tokens, p.num_blocks - 1) + 1;
        LaunchKernel(blocks, 512, dev).enable_pdl(kUsePDL)(kernel, push,
          static_cast<const bf16_t*>(dense_exp_out.data_ptr()),
            static_cast<const float*>(partial_f32.data_ptr()),
            max_routes,
            static_cast<const float*>(topk_weights.data_ptr()),
            static_cast<const bf16_t*>(post_expert_w.data_ptr()),
            static_cast<const int32_t*>(slot_dense_pos.data_ptr()),
            static_cast<bf16_t*>(out.data_ptr()),
            num_tokens,
            static_cast<float>(post_eps));
      } else {
        LaunchKernel(num_tokens, 512, dev).enable_pdl(kUsePDL)(
            muse_hopper_moe::post_expert_norm_sum_dense_kernel<4096, 8, kSK2, kUsePDL>,
          static_cast<const bf16_t*>(dense_exp_out.data_ptr()),
            static_cast<const float*>(partial_f32.data_ptr()),
            max_routes,
            static_cast<const float*>(topk_weights.data_ptr()),
            static_cast<const bf16_t*>(post_expert_w.data_ptr()),
            static_cast<const int32_t*>(slot_dense_pos.data_ptr()),
            static_cast<bf16_t*>(out.data_ptr()),
            num_tokens,
            static_cast<float>(post_eps));
      }
    };

    auto run_gemv1 = [&]<int kSK1>() {
      const uint32_t grid1 = static_cast<uint32_t>(
          std::min<int>(max_chunks * 64 * kSK1, static_cast<int>(num_sms) * 6));
      LaunchKernel(grid1, 256, dev).enable_pdl(kUsePDL)(
          muse_hopper_moe::nvfp4_gemv_moe_kernel<true, kSK1, kUsePDL>,
          static_cast<const bf16_t*>(x.data_ptr()),
          static_cast<const uint4*>(w13_packed.data_ptr()),
          static_cast<const uint2*>(sf13_packed.data_ptr()),
          static_cast<const float*>(w13_gs.data_ptr()),
          static_cast<const int32_t*>(sorted_route_ids.data_ptr()),
          static_cast<const int4*>(chunk_info.data_ptr()),
          static_cast<int32_t*>(num_chunks.data_ptr()),
          max_routes,
          static_cast<bf16_t*>(inter_buf.data_ptr()),
          static_cast<float*>(partial_f32.data_ptr()));
      if constexpr (kSK1 > 1) {
        const uint32_t red_grid = static_cast<uint32_t>(std::min<int64_t>(max_routes * 2, num_sms * 8));
        LaunchKernel(red_grid, 256, dev).enable_pdl(kUsePDL)(
            muse_hopper_moe::swiglu_reduce_splitk_kernel<kSK1, kUsePDL>,
            static_cast<const float*>(partial_f32.data_ptr()),
            static_cast<const int32_t*>(num_chunks.data_ptr()),
            max_routes,
            static_cast<bf16_t*>(inter_buf.data_ptr()));
      }
    };

    auto run_gemv2_and_finalize = [&]<int kSK2>() {
      const uint32_t grid2 = static_cast<uint32_t>(
          std::min<int>(max_chunks * 64 * kSK2, static_cast<int>(num_sms) * 8));
      LaunchKernel(grid2, 128, dev).enable_pdl(kUsePDL)(
          muse_hopper_moe::nvfp4_gemv_moe_kernel<false, kSK2, kUsePDL>,
          static_cast<const bf16_t*>(inter_buf.data_ptr()),
          static_cast<const uint4*>(w2_packed.data_ptr()),
          static_cast<const uint2*>(sf2_packed.data_ptr()),
          static_cast<const float*>(w2_gs.data_ptr()),
          static_cast<const int32_t*>(sorted_route_ids.data_ptr()),
          static_cast<const int4*>(chunk_info.data_ptr()),
          static_cast<int32_t*>(num_chunks.data_ptr()),
          max_routes,
          static_cast<bf16_t*>(dense_exp_out.data_ptr()),
          static_cast<float*>(partial_f32.data_ptr()));

      finalize.template operator()<kSK2>();
    };

    // Larger batches contain expert chunks of unequal lengths. Queue several waves
    // so the hardware can give the next tile to an SM as soon as it becomes available.
    const int waves = std::min(4, (static_cast<int>(num_tokens) + 15) / 16);
    auto run_gemm1 = [&]<int kMaxM, int kSK1>() {
      constexpr bool kDyn = (kMaxM == 64);
      constexpr int kMinBlk = (kMaxM == 64) ? 3 : 4;
      constexpr uint32_t kDynBytes = kDyn ? sizeof(muse_hopper_moe::WgmmaMoeSmem4<true, 64>) : 0;
      constexpr auto k1 = muse_hopper_moe::nvfp4_wgmma_moe_kernel<true, kMaxM, kSK1, kMinBlk, kDyn, kUsePDL>;
      if constexpr (kDyn) {
        runtime::set_max_dynamic_smem_per_device<k1>(dev.device_id, kDynBytes);
      }
      const uint32_t grid1 = static_cast<uint32_t>(
          std::min<int>(max_chunks * 64 * kSK1, static_cast<int>(num_sms) * kMinBlk * waves));
      constexpr bool clustered = kMaxM <= 16 && kSK1 == 2;
      auto launch = LaunchKernel(clustered ? grid1 / kSK1 * kSK1 : grid1, 256, dev, kDynBytes);
      if constexpr (clustered) launch.enable_cluster(dim3(kSK1, 1, 1));
      launch.enable_pdl(kUsePDL)(
          k1,
          static_cast<const bf16_t*>(x.data_ptr()),
          static_cast<const uint4*>(w13_packed.data_ptr()),
          static_cast<const uint2*>(sf13_packed.data_ptr()),
          static_cast<const float*>(w13_gs.data_ptr()),
          static_cast<const int32_t*>(sorted_route_ids.data_ptr()),
          static_cast<const int4*>(chunk_info.data_ptr()),
          static_cast<int32_t*>(num_chunks.data_ptr()),
          max_routes,
          static_cast<bf16_t*>(inter_buf.data_ptr()),
          static_cast<float*>(partial_f32.data_ptr()));
      if constexpr (kSK1 > 1 && !clustered) {
        const uint32_t red_grid = static_cast<uint32_t>(std::min<int64_t>(max_routes * 2, num_sms * 8));
        LaunchKernel(red_grid, 256, dev).enable_pdl(kUsePDL)(
            muse_hopper_moe::swiglu_reduce_splitk_kernel<kSK1, kUsePDL>,
            static_cast<const float*>(partial_f32.data_ptr()),
            static_cast<const int32_t*>(num_chunks.data_ptr()),
            max_routes,
            static_cast<bf16_t*>(inter_buf.data_ptr()));
      }
    };

    auto run_gemm2_and_finalize = [&]<int kMaxM, int kSK2>() {
      constexpr int kMinBlk = (kMaxM == 64) ? 5 : ((kMaxM == 8) ? 8 : 6);
      const uint32_t grid2 = static_cast<uint32_t>(
          std::min<int>(max_chunks * 64 * kSK2, static_cast<int>(num_sms) * kMinBlk * waves));
      constexpr bool clustered = kMaxM <= 16 && kSK2 == 2;
      auto launch = LaunchKernel(clustered ? grid2 / kSK2 * kSK2 : grid2, 128, dev);
      if constexpr (clustered) launch.enable_cluster(dim3(kSK2, 1, 1));
      launch.enable_pdl(kUsePDL)(
          muse_hopper_moe::nvfp4_wgmma_moe_kernel<false, kMaxM, kSK2, kMinBlk, false, kUsePDL>,
          static_cast<const bf16_t*>(inter_buf.data_ptr()),
          static_cast<const uint4*>(w2_packed.data_ptr()),
          static_cast<const uint2*>(sf2_packed.data_ptr()),
          static_cast<const float*>(w2_gs.data_ptr()),
          static_cast<const int32_t*>(sorted_route_ids.data_ptr()),
          static_cast<const int4*>(chunk_info.data_ptr()),
          static_cast<int32_t*>(num_chunks.data_ptr()),
          max_routes,
          static_cast<bf16_t*>(dense_exp_out.data_ptr()),
          static_cast<float*>(partial_f32.data_ptr()));

      finalize.template operator()<clustered ? 1 : kSK2>();
    };

    if (chunk_max_m == 1) {
      if (split_k1 == 8) run_gemv1.template operator()<8>();
      else if (split_k1 == 4) run_gemv1.template operator()<4>();
      else if (split_k1 == 2) run_gemv1.template operator()<2>();
      else run_gemv1.template operator()<1>();

      if (split_k2 == 8) run_gemv2_and_finalize.template operator()<8>();
      else if (split_k2 == 4) run_gemv2_and_finalize.template operator()<4>();
      else if (split_k2 == 2) run_gemv2_and_finalize.template operator()<2>();
      else run_gemv2_and_finalize.template operator()<1>();
    } else if (chunk_max_m <= 8) {
      if (split_k1 == 8) run_gemm1.template operator()<8, 8>();
      else if (split_k1 == 4) run_gemm1.template operator()<8, 4>();
      else if (split_k1 == 2) run_gemm1.template operator()<8, 2>();
      else run_gemm1.template operator()<8, 1>();

      if (split_k2 == 8) run_gemm2_and_finalize.template operator()<8, 8>();
      else if (split_k2 == 4) run_gemm2_and_finalize.template operator()<8, 4>();
      else if (split_k2 == 2) run_gemm2_and_finalize.template operator()<8, 2>();
      else run_gemm2_and_finalize.template operator()<8, 1>();
    } else if (chunk_max_m <= 16) {
      if (split_k1 == 8) run_gemm1.template operator()<16, 8>();
      else if (split_k1 == 4) run_gemm1.template operator()<16, 4>();
      else if (split_k1 == 2) run_gemm1.template operator()<16, 2>();
      else run_gemm1.template operator()<16, 1>();

      if (split_k2 == 8) run_gemm2_and_finalize.template operator()<16, 8>();
      else if (split_k2 == 4) run_gemm2_and_finalize.template operator()<16, 4>();
      else if (split_k2 == 2) run_gemm2_and_finalize.template operator()<16, 2>();
      else run_gemm2_and_finalize.template operator()<16, 1>();
    } else {
      if (split_k1 == 4) run_gemm1.template operator()<64, 4>();
      else if (split_k1 == 2) run_gemm1.template operator()<64, 2>();
      else run_gemm1.template operator()<64, 1>();

      if (split_k2 == 4) run_gemm2_and_finalize.template operator()<64, 4>();
      else if (split_k2 == 2) run_gemm2_and_finalize.template operator()<64, 2>();
      else run_gemm2_and_finalize.template operator()<64, 1>();
    }
  }
};

}  // namespace sglang
