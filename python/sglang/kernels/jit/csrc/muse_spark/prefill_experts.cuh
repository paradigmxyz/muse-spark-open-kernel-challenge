// Routed NVFP4 experts of Muse Spark for prompt-sized batches on sm_90a: a grouped NVFP4 x BF16 GEMM pair in one
// persistent launch. out^T[w_rows, tokens] = W_e[w_rows, K] (NVFP4, dequantized in registers) x X^T[K, tokens] (BF16):
// one producer warpgroup issuing cp.async.bulk, two consumer warpgroups running wgmma m64nNk16 with the weights as the
// register A operand. Token tiles of 32..256 rows per expert, both GEMMs in one work queue; a GEMM2 item waits until
// all GEMM1 n-tiles of its token tile are written.
//
// Supported shape only (the launchers check it; the Python caller keeps every other configuration on Marlin): hidden
// size = intermediate size = 4096, 32 local experts, top-8 routing, NVFP4 weights in Marlin's repacked bank.
//
// Derived from muse_prefill_layer.py of https://github.com/vjeux/okc-2026, commit f35a41e.
// Copyright vjeux. Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in
// compliance with the License. You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0.
// Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
// an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
// specific language governing permissions and limitations under the License.
// Modified for SGLang: only the fused persistent path is kept (the per-tile and two-launch GEMMs, the combine in the
// tail, the routing and combine kernels, the exact block-scale decode, the timeline and the tuning switches are
// removed); ported to tvm-ffi and load_jit; the gather takes rows the caller already normalized; the weight blocks are
// rewritten from Marlin's bank once per call (convert_bank_kernel), so Marlin keeps its tensors and runs at every
// other token count.

#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <cstdint>
#include <cuda_bf16.h>

#define DEVI __device__ __forceinline__
#define SZ(x) static_cast<std::size_t>(x)

namespace sglang {

namespace device::prefill_experts {

// Every consumer lane arrives on a ring slot's empty barrier (count 32 per consumer warp), so each lane's own generic
// reads of the slot are ordered before its own arrive, without a warp barrier.
constexpr int kReleaseLanes = 32;
constexpr int KS = 64;      // k-stages of 64 elements (K = 4096)
constexpr int WBLK = 4608;  // bytes per (ntile, kstage) weight block: 4096 code bytes + 512 scale bytes

DEVI uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

DEVI void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
DEVI void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred P1;\nWAIT_%=:\n"
      "mbarrier.try_wait.parity.shared.b64 P1, [%0], %1;\n"
      "@!P1 bra WAIT_%=;\n}\n" ::"r"(bar),
      "r"(parity)
      : "memory");
}
DEVI void mbar_arrive(uint32_t bar) {
  uint64_t state;
  asm volatile("mbarrier.arrive.shared.b64 %0, [%1];" : "=l"(state) : "r"(bar) : "memory");
}

DEVI void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
// L2 prefetch of a weight block kL2PrefetchStages stages ahead of its TMA load (fire and forget: no smem, no barrier),
// so the weight stream keeps more bytes in flight than the 4-slot ring holds (measured on H200: +0.3%).
constexpr int kL2PrefetchStages = 1;
DEVI void prefetch_l2(const void* src, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(src), "r"(bytes) : "memory");
}
// A ring slot whose weight codes and scales the consumers read with generic loads (LDS) is about to be overwritten by
// the async proxy (bulk copy): after the empty-barrier acquire, a proxy fence orders those generic reads before the
// async writes (PTX memory model).
DEVI void slot_proxy_fence() {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}
DEVI void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst),
               "l"(src),
               "r"(bytes),
               "r"(bar)
               : "memory");
}
// shared -> global bulk copy (async proxy), tracked per thread with bulk groups
DEVI void bulk_s2g(void* dst, uint32_t src, uint32_t bytes) {
  asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" ::"l"(dst), "r"(src), "r"(bytes)
               : "memory");
}
DEVI void wg_fence() {
  asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
}
DEVI void wg_commit() {
  asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
}
template <int N>
DEVI void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory");
}

DEVI void named_bar_sync(int id, int n) {
  asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory");
}

// SwiGLU's x * sigmoid(x) in FP32, written as SGLang's activation kernel writes it (elementwise/activation.cuh):
// x / (1 + exp(-x)). Large negative x gives exp = inf and a result of zero, as there.
DEVI float silu_f32(float x) {
  return x / (1.0f + expf(-x));
}

// wgmma descriptor for a K-major, 128B-swizzled B tile (rows of 128 B, 8-row atoms of 1024 B).
DEVI uint64_t desc_sw128(uint32_t saddr) {
  uint64_t d = 0;
  d |= (uint64_t)((saddr & 0x3FFFF) >> 4);
  d |= (uint64_t)1 << 16;            // LBO (unused for swizzled K-major)
  d |= (uint64_t)(1024 >> 4) << 32;  // SBO: 8 rows x 128 B
  d |= (uint64_t)1 << 62;            // SWIZZLE_128B
  return d;
}

template <int N>
DEVI void wgmma_rs(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d);
template <>
DEVI void wgmma_rs<32>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {"
      "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15 "
      "}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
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
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}

template <>
DEVI void wgmma_rs<64>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {"
      "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, "
      "%21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31 "
      "}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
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
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}

template <>
DEVI void wgmma_rs<128>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {"
      "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, "
      "%21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, "
      "%40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, "
      "%59, %60, %61, %62, %63 "
      "}, {%64, %65, %66, %67}, %68, p, 1, 1, 0;\n}\n"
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
        "+f"(d[31]),
        "+f"(d[32]),
        "+f"(d[33]),
        "+f"(d[34]),
        "+f"(d[35]),
        "+f"(d[36]),
        "+f"(d[37]),
        "+f"(d[38]),
        "+f"(d[39]),
        "+f"(d[40]),
        "+f"(d[41]),
        "+f"(d[42]),
        "+f"(d[43]),
        "+f"(d[44]),
        "+f"(d[45]),
        "+f"(d[46]),
        "+f"(d[47]),
        "+f"(d[48]),
        "+f"(d[49]),
        "+f"(d[50]),
        "+f"(d[51]),
        "+f"(d[52]),
        "+f"(d[53]),
        "+f"(d[54]),
        "+f"(d[55]),
        "+f"(d[56]),
        "+f"(d[57]),
        "+f"(d[58]),
        "+f"(d[59]),
        "+f"(d[60]),
        "+f"(d[61]),
        "+f"(d[62]),
        "+f"(d[63])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}

template <>
DEVI void wgmma_rs<160>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %85, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n160k16.f32.bf16.bf16 {"
      "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, "
      "%21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, "
      "%40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, "
      "%59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, "
      "%78, %79 "
      "}, {%80, %81, %82, %83}, %84, p, 1, 1, 0;\n}\n"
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
        "+f"(d[31]),
        "+f"(d[32]),
        "+f"(d[33]),
        "+f"(d[34]),
        "+f"(d[35]),
        "+f"(d[36]),
        "+f"(d[37]),
        "+f"(d[38]),
        "+f"(d[39]),
        "+f"(d[40]),
        "+f"(d[41]),
        "+f"(d[42]),
        "+f"(d[43]),
        "+f"(d[44]),
        "+f"(d[45]),
        "+f"(d[46]),
        "+f"(d[47]),
        "+f"(d[48]),
        "+f"(d[49]),
        "+f"(d[50]),
        "+f"(d[51]),
        "+f"(d[52]),
        "+f"(d[53]),
        "+f"(d[54]),
        "+f"(d[55]),
        "+f"(d[56]),
        "+f"(d[57]),
        "+f"(d[58]),
        "+f"(d[59]),
        "+f"(d[60]),
        "+f"(d[61]),
        "+f"(d[62]),
        "+f"(d[63]),
        "+f"(d[64]),
        "+f"(d[65]),
        "+f"(d[66]),
        "+f"(d[67]),
        "+f"(d[68]),
        "+f"(d[69]),
        "+f"(d[70]),
        "+f"(d[71]),
        "+f"(d[72]),
        "+f"(d[73]),
        "+f"(d[74]),
        "+f"(d[75]),
        "+f"(d[76]),
        "+f"(d[77]),
        "+f"(d[78]),
        "+f"(d[79])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}

template <>
DEVI void wgmma_rs<192>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %101, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16 {"
      "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, "
      "%21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, "
      "%40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, "
      "%59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, "
      "%78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95 "
      "}, {%96, %97, %98, %99}, %100, p, 1, 1, 0;\n}\n"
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
        "+f"(d[31]),
        "+f"(d[32]),
        "+f"(d[33]),
        "+f"(d[34]),
        "+f"(d[35]),
        "+f"(d[36]),
        "+f"(d[37]),
        "+f"(d[38]),
        "+f"(d[39]),
        "+f"(d[40]),
        "+f"(d[41]),
        "+f"(d[42]),
        "+f"(d[43]),
        "+f"(d[44]),
        "+f"(d[45]),
        "+f"(d[46]),
        "+f"(d[47]),
        "+f"(d[48]),
        "+f"(d[49]),
        "+f"(d[50]),
        "+f"(d[51]),
        "+f"(d[52]),
        "+f"(d[53]),
        "+f"(d[54]),
        "+f"(d[55]),
        "+f"(d[56]),
        "+f"(d[57]),
        "+f"(d[58]),
        "+f"(d[59]),
        "+f"(d[60]),
        "+f"(d[61]),
        "+f"(d[62]),
        "+f"(d[63]),
        "+f"(d[64]),
        "+f"(d[65]),
        "+f"(d[66]),
        "+f"(d[67]),
        "+f"(d[68]),
        "+f"(d[69]),
        "+f"(d[70]),
        "+f"(d[71]),
        "+f"(d[72]),
        "+f"(d[73]),
        "+f"(d[74]),
        "+f"(d[75]),
        "+f"(d[76]),
        "+f"(d[77]),
        "+f"(d[78]),
        "+f"(d[79]),
        "+f"(d[80]),
        "+f"(d[81]),
        "+f"(d[82]),
        "+f"(d[83]),
        "+f"(d[84]),
        "+f"(d[85]),
        "+f"(d[86]),
        "+f"(d[87]),
        "+f"(d[88]),
        "+f"(d[89]),
        "+f"(d[90]),
        "+f"(d[91]),
        "+f"(d[92]),
        "+f"(d[93]),
        "+f"(d[94]),
        "+f"(d[95])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}

template <>
DEVI void wgmma_rs<256>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %133, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {"
      "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, "
      "%21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, "
      "%40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, "
      "%59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, "
      "%78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, "
      "%97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, "
      "%113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127 "
      "}, {%128, %129, %130, %131}, %132, p, 1, 1, 0;\n}\n"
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
        "+f"(d[31]),
        "+f"(d[32]),
        "+f"(d[33]),
        "+f"(d[34]),
        "+f"(d[35]),
        "+f"(d[36]),
        "+f"(d[37]),
        "+f"(d[38]),
        "+f"(d[39]),
        "+f"(d[40]),
        "+f"(d[41]),
        "+f"(d[42]),
        "+f"(d[43]),
        "+f"(d[44]),
        "+f"(d[45]),
        "+f"(d[46]),
        "+f"(d[47]),
        "+f"(d[48]),
        "+f"(d[49]),
        "+f"(d[50]),
        "+f"(d[51]),
        "+f"(d[52]),
        "+f"(d[53]),
        "+f"(d[54]),
        "+f"(d[55]),
        "+f"(d[56]),
        "+f"(d[57]),
        "+f"(d[58]),
        "+f"(d[59]),
        "+f"(d[60]),
        "+f"(d[61]),
        "+f"(d[62]),
        "+f"(d[63]),
        "+f"(d[64]),
        "+f"(d[65]),
        "+f"(d[66]),
        "+f"(d[67]),
        "+f"(d[68]),
        "+f"(d[69]),
        "+f"(d[70]),
        "+f"(d[71]),
        "+f"(d[72]),
        "+f"(d[73]),
        "+f"(d[74]),
        "+f"(d[75]),
        "+f"(d[76]),
        "+f"(d[77]),
        "+f"(d[78]),
        "+f"(d[79]),
        "+f"(d[80]),
        "+f"(d[81]),
        "+f"(d[82]),
        "+f"(d[83]),
        "+f"(d[84]),
        "+f"(d[85]),
        "+f"(d[86]),
        "+f"(d[87]),
        "+f"(d[88]),
        "+f"(d[89]),
        "+f"(d[90]),
        "+f"(d[91]),
        "+f"(d[92]),
        "+f"(d[93]),
        "+f"(d[94]),
        "+f"(d[95]),
        "+f"(d[96]),
        "+f"(d[97]),
        "+f"(d[98]),
        "+f"(d[99]),
        "+f"(d[100]),
        "+f"(d[101]),
        "+f"(d[102]),
        "+f"(d[103]),
        "+f"(d[104]),
        "+f"(d[105]),
        "+f"(d[106]),
        "+f"(d[107]),
        "+f"(d[108]),
        "+f"(d[109]),
        "+f"(d[110]),
        "+f"(d[111]),
        "+f"(d[112]),
        "+f"(d[113]),
        "+f"(d[114]),
        "+f"(d[115]),
        "+f"(d[116]),
        "+f"(d[117]),
        "+f"(d[118]),
        "+f"(d[119]),
        "+f"(d[120]),
        "+f"(d[121]),
        "+f"(d[122]),
        "+f"(d[123]),
        "+f"(d[124]),
        "+f"(d[125]),
        "+f"(d[126]),
        "+f"(d[127])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}

DEVI uint32_t bf162_u32(__nv_bfloat162 v) {
  return *reinterpret_cast<uint32_t*>(&v);
}
DEVI __nv_bfloat162 u32_bf162(uint32_t v) {
  return *reinterpret_cast<__nv_bfloat162*>(&v);
}

// Two E4M3 block scales of one k16 step (low byte: row g, high byte: row g+8) -> bf16x2 of scale * 2^119, straight
// from the 32-bit word holding two steps' pairs: the byte permute selects bytes 0,1 (hi = 0) or 2,3 (hi = 1) itself, so
// no shift or mask (hi is a compile-time constant in the unrolled loops). For a normal E4M3 byte b the bf16 bits of
// value * 2^119 are exactly (b << 4) + 0x7780 (exponent rebias 120 + 119, mantissa bits moved up 4); prefill_bank_ok
// keeps a layer with any zero or subnormal block scale on Marlin.
DEVI uint32_t scale_pair_sel(uint32_t w, int hi, uint32_t m16 = 16u) {
  return __byte_perm(w, 0u, hi ? 0x4342 : 0x4140) * m16 + 0x77807780u;  // m16 opaque: IMAD on the FMA pipe
}

// 8 E2M1 codes -> 4 bf16x2 A-fragment registers (scaled). The bank rewrite places each code's bits so that a register
// half holds (sign << 15 | magnitude << 6), which as bf16 bits is exactly e2m1 * 2^-126 (subnormal for magnitude 1),
// times scale * 2^119. 7 integer-pipe ops + 2 IMAD shifts per 8 weights: the shifts are multiplies by 16 / 64 held in
// registers (m16, m64: host values for small token tiles), which run on the FMA pipe as IMAD instead of on the
// half-rate integer pipe. Bit positions in q (m0, m1, m2, sign):
//   a0: code A (6, 7, 8, 15),   code B (22, 23, 24, 31)   q & M
//   a1: code A (2, 3, 4, 11),   code B (18, 19, 20, 27)   (q * 16) & M
//   a2: code A (28, 29, 30, 5), code B (12, 13, 14, 21)   rotl(q, 10) & M
//   a3: code A (0, 1, 26, 9),   code B (16, 17, 10, 25)   (q * 64) & 0x80C080C0 | rotl(q, 14) & 0x01000100
DEVI void convert8(uint32_t q, uint32_t sb, uint32_t (&a)[4], uint32_t m16 = 16u, uint32_t m64 = 64u) {
  const __nv_bfloat162 s = u32_bf162(sb);
  const __nv_bfloat162 slo = __low2bfloat162(s), shi = __high2bfloat162(s);
  constexpr uint32_t M = 0x81C081C0u;
  const uint32_t r0 = q & M;
  const uint32_t r1 = (q * m16) & M;
  const uint32_t r2 = __funnelshift_l(q, q, 10) & M;
  const uint32_t r3 = ((q * m64) & 0x80C080C0u) | (__funnelshift_l(q, q, 14) & 0x01000100u);
  a[0] = bf162_u32(__hmul2(u32_bf162(r0), slo));
  a[1] = bf162_u32(__hmul2(u32_bf162(r1), shi));
  a[2] = bf162_u32(__hmul2(u32_bf162(r2), slo));
  a[3] = bf162_u32(__hmul2(u32_bf162(r3), shi));
}

struct Args {
  const uint8_t* wrep;  // [E][NT][KS][WBLK]
  const uint8_t* xt;    // activations in tile layout (byte base; a tile starting at row r0 is at r0 * 8192)
  const int4* tiles;    // (expert, row0, n, 0)
  const int* ntiles;    // device scalar
  const float* gscale;  // [E]
  uint8_t* out;         // GATED: tile layout (bytes); else row-major bf16 [rows, 4096]
  int NT;
  int* counter;           // persistent kernel work queue (zeroed before launch)
  uint32_t mul16, mul64;  // 16 and 64, from the host: multiplies by them stay IMAD (FMA-heavy pipe), since ptxas sees
                          // through an inline-asm zero and turns `x * (16 + 0)` back into an integer-pipe shift
};
// ---- persistent variant: grid = #SMs, items (tile, ntile) round-robin, fixed slot ring + separate staging ----
constexpr int SLOT = 43008;  // bytes per ring slot (1024-aligned): fits kps k-stages of any tile size
constexpr int NSLOT = 4;
constexpr int STG_BYTES = 45056;  // epilogue staging

// k-blocks per ring stage by token-tile size (a stage must fit SLOT: N=32 allows 1/2/4, N=64 and 128 1/2, N>=160 1)
constexpr int kKps32 = 4, kKps64 = 2, kKps128 = 2;
constexpr int kGroup4MaxN = 128;  // token tiles up to this size commit one wgmma group per stage (see GROUP4)
// tile widths: 32, 64 (small: weight-conversion-bound), 128 (two k-blocks a stage), 160, 192 and 256 (one k-block a
// stage); an expert's last tile is the narrowest width that holds its remaining rows (rem_tile)
DEVI int kps_for(int n) {
  return n >= 160 ? 1 : (n <= 32 ? kKps32 : (n <= 64 ? kKps64 : kKps128));
}
// a stage (kps k-blocks of X and W) must fit its ring slot and kps must divide the 64 k-blocks
static_assert(kKps32 * (32 * 128 + WBLK) <= SLOT && 64 % kKps32 == 0, "kKps32: stage does not fit a ring slot");
static_assert(kKps64 * (64 * 128 + WBLK) <= SLOT && 64 % kKps64 == 0, "kKps64: stage does not fit a ring slot");
static_assert(kKps128 * (128 * 128 + WBLK) <= SLOT && 64 % kKps128 == 0, "kKps128: stage does not fit a ring slot");
static_assert(256 * 128 + WBLK <= SLOT, "N=256 stage does not fit a ring slot");

// Copy-out queue in shared memory: pubq = base + 256, 8 entries of 32 bytes {dst, done, kind,
// bytes or tokens}; base + 240 = jobs published (st.release by consumer thread 0; negative = -(count + 1) at exit),
// base + 244 = consumer thread 0's own count, base + 248 = jobs whose staging reads the publisher has finished.
DEVI void enqueue_out(volatile long long* pubq, void* dst, int* done, int kind, int amount) {
  volatile int* cnt = reinterpret_cast<volatile int*>(pubq) - 3;  // base + 244
  const int n = *cnt;
  volatile long long* e = pubq + 4 * (n & 7);
  e[0] = (long long)dst;
  e[1] = (long long)done;
  reinterpret_cast<volatile int*>(e)[4] = kind;
  reinterpret_cast<volatile int*>(e)[5] = amount;
  *cnt = n + 1;
  asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(smem_u32((const void*)(pubq - 2))), "r"(n + 1) : "memory");
}
// consumer thread 0: wait until the publisher has read every queued staging buffer
DEVI void wait_staging_free(volatile long long* pubq) {
  const int n = *(reinterpret_cast<volatile int*>(pubq) - 3);
  const uint32_t a = smem_u32((const void*)(reinterpret_cast<volatile int*>(pubq) - 2));  // base + 248
  while (true) {
    int f;
    asm volatile("ld.acquire.cta.shared.b32 %0, [%1];" : "=r"(f) : "r"(a) : "memory");
    if (f >= n) break;
  }
}

// pubq: instead of fencing and bumping `done` itself, the consumers hand the GEMM1 n-tile's
// completion to the producer warpgroup's publisher warp (smem queue at pubq = base + 256, published count at base +
// 240, consumer thread 0's running count at base + 244), so the next item's main loop does not wait for the store
// fence. Fused kernel thread layout: the producer warpgroup at threads 0..127 (thread 0 issues every item's loads, warp
// 1 is the publisher), the two consumer warpgroups at 128..383.
constexpr int kConsumerBase = 128;  // first consumer thread
constexpr int kFusedThreads = 384;
template <int N>
DEVI void consumer_item(
    const Args& p,
    uint8_t* ring,
    uint8_t* stg,
    uint32_t bars,
    int& slot,
    uint32_t& ph,
    int e,
    int row0,
    int ntile,
    bool GATED,
    int* done,
    volatile long long* pubq) {
  // small tiles: multipliers ptxas cannot see (host values), so the shifts run as IMAD on the FMA-heavy pipe (only for
  // tiles up to 64 tokens: N = 128 measured 2-3% slower with them)
  const uint32_t m16 = N <= 64 ? p.mul16 : 16u;
  const uint32_t m64 = N <= 64 ? p.mul64 : 64u;
  constexpr int KPS = N >= 160 ? 1 : (N <= 32 ? kKps32 : (N <= 64 ? kKps64 : kKps128));
  constexpr int XB = N * 128;  // X bytes per k-stage
  const int ctid = threadIdx.x - kConsumerBase;
  const int wg = ctid >> 7;
  const int w = (ctid >> 5) & 3;
  const int lane = ctid & 31;
  const int g = lane >> 2;
  // small token tiles: the wgmma is short, so one commit group carries a whole k-stage (4 x k16) and the next
  // stage's conversions overlap it (one group in flight, double-buffered A fragments)
  constexpr bool GROUP4 = N <= kGroup4MaxN;
  // small token tiles: a commit group's MMAs are shorter than the wgmma latency, so consecutive groups accumulate into
  // two independent register sets (summed before the epilogue) instead of one dependency chain; 32-token tiles also
  // alternate the k16 steps of a group between two sets (four in all). A row's sums therefore depend on its tile width:
  // outputs are deterministic for a given batch, not batch-invariant.
  constexpr int NACC = GROUP4 ? (N <= 32 ? 4 : 2) : 1;
  float acc[128];
  float acc2[128];             // only the first N/2 are live (and only when NACC > 1)
  float acc3[128], acc4[128];  // NACC == 4 only
#pragma unroll
  for (int i = 0; i < N / 2; ++i)
    acc[i] = 0.f;
#pragma unroll
  for (int i = 0; i < (NACC > 1 ? N / 2 : 0); ++i)
    acc2[i] = 0.f;
#pragma unroll
  for (int i = 0; i < (NACC > 2 ? N / 2 : 0); ++i)
    acc3[i] = 0.f;
#pragma unroll
  for (int i = 0; i < (NACC > 3 ? N / 2 : 0); ++i)
    acc4[i] = 0.f;
  // two A-fragment buffers (k-block parity), one MMA group behind
  uint32_t afrag[GROUP4 ? 8 : 2][4];
  int prev = -1;
  const int woff = ((wg * 4 + w) * 32 + lane) * 16, soff = 4096 + ((wg * 4 + w) * 8 + g) * 8;
  // packed weights/scales are loaded one k-block ahead, across stage boundaries too
  mbar_wait(bars + 8 * slot, ph);
  uint4 nwq = *reinterpret_cast<const uint4*>(ring + slot * SLOT + KPS * XB + woff);
  uint2 nsc = *reinterpret_cast<const uint2*>(ring + slot * SLOT + KPS * XB + soff);
  for (int it = 0; it < KS / KPS; ++it) {
    // per-stage descriptor base and weight/scale base pointers (constant per-k-block offsets)
    uint8_t* st = ring + slot * SLOT;
    const uint8_t* wbase = st + KPS * XB + woff;
    const uint8_t* sbase = st + KPS * XB + soff;
    const uint64_t dbase = desc_sw128(smem_u32(st));
    if (it > 0) {
      mbar_wait(bars + 8 * slot, ph);
      nwq = *reinterpret_cast<const uint4*>(wbase);
      nsc = *reinterpret_cast<const uint2*>(sbase);
    }
#pragma unroll
    for (int kk = 0; kk < KPS; ++kk) {
      const uint4 wq = nwq;
      const uint2 sc = nsc;
      if (kk + 1 < KPS) {
        nwq = *reinterpret_cast<const uint4*>(wbase + (kk + 1) * WBLK);
        nsc = *reinterpret_cast<const uint2*>(sbase + (kk + 1) * WBLK);
      }
      // the k-block's X tile sits kk * XB bytes into the slot: its descriptor is the slot's plus kk * XB / 16
      const uint64_t desc = dbase + (uint64_t)((kk * XB) >> 4);
      if constexpr (GROUP4) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;
          const uint32_t sw = j < 2 ? sc.x : sc.y;  // scales of k16 steps (j & ~1, j | 1): bytes 0,1 and 2,3
          convert8(q, scale_pair_sel(sw, j & 1, m16), afrag[(kk & 1) * 4 + j], m16, m64);
        }
        {
          wg_fence();
#pragma unroll
          for (int j = 0; j < 4; ++j)
            wgmma_rs<N>(
                NACC > 2 ? ((kk & 1) ? ((j & 1) ? acc4 : acc2) : ((j & 1) ? acc3 : acc))
                         : ((NACC > 1 && (kk & 1)) ? acc2 : acc),
                afrag[(kk & 1) * 4 + j],
                desc + 2 * j,
                1);
          wg_commit();
          wg_wait<1>();
          // the previous stage's MMAs are complete after the first wait of this stage: hand its slot back early
          if (kk == 0 && prev >= 0) mbar_arrive(bars + 8 * NSLOT + 8 * prev);
        }
      } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;
          const uint32_t sw = j < 2 ? sc.x : sc.y;  // scales of k16 steps (j & ~1, j | 1): bytes 0,1 and 2,3
          convert8(q, scale_pair_sel(sw, j & 1, m16), afrag[j & 1], m16, m64);
          wg_fence();
          wgmma_rs<N>(acc, afrag[j & 1], desc + 2 * j, 1);
          wg_commit();
          wg_wait<1>();
          if (kk == 0 && j == 0 && prev >= 0) mbar_arrive(bars + 8 * NSLOT + 8 * prev);
        }
      }
    }
    prev = slot;
    if (++slot == NSLOT) {
      slot = 0;
      ph ^= 1;
    }
  }
  wg_wait<0>();
  mbar_arrive(bars + 8 * NSLOT + 8 * prev);
  if constexpr (NACC > 3) {
#pragma unroll
    for (int i = 0; i < N / 2; ++i)
      acc[i] = (acc[i] + acc3[i]) + (acc2[i] + acc4[i]);
  } else if constexpr (NACC > 2) {
#pragma unroll
    for (int i = 0; i < N / 2; ++i)
      acc[i] = (acc[i] + acc2[i]) + acc3[i];
  } else if constexpr (NACC > 1) {
#pragma unroll
    for (int i = 0; i < N / 2; ++i)
      acc[i] += acc2[i];
  }
  // ---- epilogue through the dedicated staging buffer ----
  const float cs = p.gscale[e] * 128.f;
  if (ctid == 0) wait_staging_free(pubq);
  named_bar_sync(1, 256);  // previous item's copy-out is done with the staging buffer
  if (GATED) {
    const int q = wg * 4 + w;
    // stmatrix.trans: the accumulator fragment of an 8-token group is an 8x8 matrix [row g][token]; stored transposed,
    // each token's 8 rows (16 bytes) land in its tile-layout chunk in one instruction per 4 groups
#pragma unroll
    for (int j4 = 0; j4 < N / 32; ++j4) {
      uint32_t r[4];
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int jj = 4 * j4 + u;
        const float h0 = silu_f32(acc[4 * jj] * cs) * (acc[4 * jj + 2] * cs);
        const float h1 = silu_f32(acc[4 * jj + 1] * cs) * (acc[4 * jj + 3] * cs);
        r[u] = bf162_u32(__floats2bfloat162_rn(h0, h1));
      }
      const int rr = lane & 7, tokr = 8 * (4 * j4 + (lane >> 3)) + rr;
      const uint32_t addr = smem_u32(stg + tokr * 128 + ((q ^ rr) << 4));
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(addr),
                   "r"(r[0]),
                   "r"(r[1]),
                   "r"(r[2]),
                   "r"(r[3])
                   : "memory");
    }
    // the publisher warp copies the staged tile out (bulk copy) and then publishes `done`
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    named_bar_sync(1, 256);
    if (ctid == 0) enqueue_out(pubq, p.out + (size_t)row0 * 8192 + (size_t)ntile * N * 128, done, 0, N * 128);
  } else {
    // halves of up to 128 tokens through the 128-row staging buffer: half 1 (tiles over 128 rows) holds N - 128 rows
    auto gemm2_half = [&]<int half, int NJ>() {
      static_assert(NJ >= 2 && NJ % 2 == 0, "stmatrix stores pairs of 8-token groups");
      if (half) named_bar_sync(1, 256);  // (half 0 was copied out by the consumers themselves)
      // stmatrix.trans: per 8-token group, two 8x8 matrices (this warp's columns 16w..16w+7 and 16w+8..16w+15)
#pragma unroll
      for (int j2 = 0; j2 < NJ / 2; ++j2) {
        uint32_t r[4];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          const int ai = 4 * (2 * j2 + u + half * 16);
          r[2 * u] = bf162_u32(__floats2bfloat162_rn(acc[ai] * cs, acc[ai + 1] * cs));
          r[2 * u + 1] = bf162_u32(__floats2bfloat162_rn(acc[ai + 2] * cs, acc[ai + 3] * cs));
        }
        const int m = lane >> 3, rr = lane & 7;
        const int tl = 8 * (2 * j2 + (m >> 1)) + rr;
        const uint32_t addr = smem_u32(stg + tl * 272 + ((wg * 4 + w) * 16 + 8 * (m & 1)) * 2);
        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(addr),
                     "r"(r[0]),
                     "r"(r[1]),
                     "r"(r[2]),
                     "r"(r[3])
                     : "memory");
      }
      constexpr int ntok = 8 * NJ;
      // the last half goes to the publisher warp (its copy loop overlaps the next item); a first half is copied by the
      // consumers, since the second half needs the staging buffer right away
      if (half == (N > 128 ? 1 : 0)) {
        named_bar_sync(1, 256);
        if (ctid == 0) enqueue_out(pubq, p.out + ((size_t)(row0 + half * 128) * 4096 + ntile * 128) * 2, done, 1, ntok);
      } else {
        named_bar_sync(1, 256);
        for (int i = ctid; i < ntok * 16; i += 256) {
          const int tl = i >> 4, c = i & 15;
          *reinterpret_cast<uint4*>(p.out + ((size_t)(row0 + half * 128 + tl) * 4096 + ntile * 128) * 2 + c * 16) =
              *reinterpret_cast<const uint4*>(stg + tl * 272 + c * 16);
        }
      }
    };
    gemm2_half.template operator()<0, (N > 128 ? 16 : N / 8)>();
    if constexpr (N > 128) gemm2_half.template operator()<1, (N - 128) / 8>();
  }
}

// ---- both expert GEMMs in one persistent launch: the queue holds every GEMM1 item, then every GEMM2 item; a GEMM2
// item's loads wait until all 64 GEMM1 n-tiles of its token tile have been written (per-tile counters) ----
// The queue cannot deadlock: items are taken in order from one atomic counter and every GEMM1 item precedes every
// GEMM2 item, so when a producer waits on a GEMM2 item's counter, every GEMM1 item has already been taken by a running
// CTA. A GEMM1 item waits on nothing but its own loads: a producer issues all of an item's loads before it takes the
// next item, and the CTA's consumers and publisher finish the item without it, so every GEMM1 item completes.
struct FusedArgs {
  Args g1, g2;  // GEMM1 (gated, writes inter in tile layout) and GEMM2 (reads inter, writes y)
  int* done;    // [max tiles] GEMM1 n-tiles finished per token tile (zeroed before launch)
};

__global__ void __launch_bounds__(kFusedThreads, 1) moe_fused_persistent(FusedArgs fa) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  const uint32_t pad = ((raw + 1023) & ~1023u) - raw;
  uint8_t* base = smem_raw + pad;
  const uint32_t bars = smem_u32(base);
  const uint32_t ibar = bars + 16 * NSLOT;
  volatile int* iring = reinterpret_cast<volatile int*>(base + 512);
  uint8_t* ring = base + 1024;
  uint8_t* stg = ring + NSLOT * SLOT;
  // publisher queue: published count at base + 240, 8 entries of 32 bytes at base + 256 (see enqueue_out)
  volatile long long* pubq = reinterpret_cast<volatile long long*>(base + 256);
  if (threadIdx.x == 0) {
    *reinterpret_cast<volatile int*>(base + 240) = 0;
    *reinterpret_cast<volatile int*>(base + 244) = 0;
    *reinterpret_cast<volatile int*>(base + 248) = 0;
    for (int s = 0; s < NSLOT; ++s) {
      mbar_init(bars + 8 * s, 1);
      mbar_init(bars + 8 * NSLOT + 8 * s, 8 * kReleaseLanes);
    }
    for (int k = 0; k < 2; ++k) {
      mbar_init(ibar + 8 * k, 1);
      mbar_init(ibar + 16 + 8 * k, 256);  // every consumer thread arrives
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  const int nt = *fa.g1.ntiles;
  const int n1 = nt * fa.g1.NT, nitems = n1 + nt * fa.g2.NT;
  int slot = 0;
  uint32_t ph = 0;
  if (threadIdx.x < kConsumerBase) {  // producer warpgroup
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
    if (threadIdx.x == 0) {  // producer: takes items from the queue and issues their loads
      int k = 0;
      uint32_t iph = 0;
      while (true) {
        mbar_wait(ibar + 16 + 8 * k, iph ^ 1);
        const int item = atomicAdd(fa.g1.counter, 1);
        iring[k] = item;
        mbar_arrive(ibar + 8 * k);
        if (item >= nitems) break;
        const bool second = item >= n1;
        const Args& p = second ? fa.g2 : fa.g1;
        const int it2 = second ? item - n1 : item;
        const int tile = it2 / p.NT, ntile = it2 - tile * p.NT;
        const int4 ti = p.tiles[tile];
        const int e = ti.x, row0 = ti.y, n = ti.z;
        if (second) {
          const int need = fa.g1.NT;
          int v;
          while (true) {
            asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(fa.done + tile) : "memory");
            if (v >= need) break;
            __nanosleep(64);
          }
          asm volatile("fence.proxy.async.global;" ::: "memory");
        }
        const int kps = kps_for(n);
        const uint32_t xb = n * 128;
        const uint8_t* wsrc = p.wrep + ((size_t)(e * p.NT + ntile) * KS) * WBLK;
        const uint8_t* xsrc = p.xt + (size_t)row0 * 8192;
        // the item's first stages: a head start while the previous item's last stages are consumed
        for (int j = 0; j < kL2PrefetchStages && j < KS / kps; ++j)
          prefetch_l2(wsrc + (size_t)j * kps * WBLK, kps * WBLK);
        for (int it = 0; it < KS / kps; ++it) {
          if (it + kL2PrefetchStages < KS / kps)
            prefetch_l2(wsrc + (size_t)(it + kL2PrefetchStages) * kps * WBLK, kps * WBLK);
          mbar_wait(bars + 8 * NSLOT + 8 * slot, ph ^ 1);
          slot_proxy_fence();
          const uint32_t full = bars + 8 * slot;
          mbar_expect_tx(full, kps * xb + kps * WBLK);
          const uint32_t dst = smem_u32(ring + slot * SLOT);
          bulk_g2s(dst, xsrc + (size_t)it * kps * xb, kps * xb, full);
          bulk_g2s(dst + kps * xb, wsrc + (size_t)it * kps * WBLK, kps * WBLK, full);
          if (++slot == NSLOT) {
            slot = 0;
            ph ^= 1;
          }
        }
        k ^= 1;
        if (k == 0) iph ^= 1;
      }
    } else if (threadIdx.x >= 32 && threadIdx.x < 64) {
      // publisher warp: copies each staged epilogue tile out with bulk copies (the consumers go on with their next
      // item), frees the staging buffer once read, and for GEMM1 tiles waits for the writes, then a GPU-scope release
      // and the tile's done counter (read with acquire by other CTAs' producers)
      const int lane = threadIdx.x - 32;
      const uint32_t stg_s = smem_u32(stg);
      int seen = 0;
      while (true) {
        int r = 0;
        if (lane == 0)
          asm volatile("ld.acquire.cta.shared.b32 %0, [%1];" : "=r"(r) : "r"(smem_u32(base + 240)) : "memory");
        r = __shfl_sync(0xffffffffu, r, 0);
        // lane 0 acquired the count; the warp barrier orders every lane's reads of the staging buffer after it
        __syncwarp();
        const int avail = r < 0 ? -r - 1 : r;
        while (seen < avail) {
          long long dst_bits = 0, done_bits = 0;
          int kind = 0, amount = 0;
          if (lane == 0) {
            volatile long long* e = pubq + 4 * (seen & 7);
            dst_bits = e[0];
            done_bits = e[1];
            kind = reinterpret_cast<volatile int*>(e)[4];
            amount = reinterpret_cast<volatile int*>(e)[5];
          }
          uint8_t* dst = reinterpret_cast<uint8_t*>(__shfl_sync(0xffffffffu, dst_bits, 0));
          int* d = reinterpret_cast<int*>(__shfl_sync(0xffffffffu, done_bits, 0));
          kind = __shfl_sync(0xffffffffu, kind, 0);
          amount = __shfl_sync(0xffffffffu, amount, 0);
          if (kind == 0) {  // one contiguous tile-layout block: a single bulk copy
            if (lane == 0) {
              bulk_s2g(dst, stg_s, amount);
              asm volatile("cp.async.bulk.commit_group;" ::: "memory");
              asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
            }
          } else {  // token rows of 256 bytes (272-byte staging pitch): the warp copies them, 16 bytes per lane
            for (int i = lane; i < amount * 16; i += 32) {
              const int tl = i >> 4, c = i & 15;
              *reinterpret_cast<uint4*>(dst + (size_t)tl * 8192 + c * 16) =
                  *reinterpret_cast<const uint4*>(stg + tl * 272 + c * 16);
            }
          }
          __syncwarp();  // after lane 0's bulk-copy read of the staging buffer has completed
          asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(smem_u32(base + 248)), "r"(seen + 1) : "memory");
          if (lane == 0) {
            if (d) {
              if (kind == 0) {  // a bulk (async-proxy) copy: wait for its writes first
                asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
                asm volatile("fence.proxy.async.global;" ::: "memory");
              }
              asm volatile("fence.acq_rel.gpu;" ::: "memory");
              atomicAdd(d, 1);
            }
          }
          ++seen;
        }
        if (r < 0) break;
        __nanosleep(64);
      }
      asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
    }
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
    int k = 0;
    uint32_t iph = 0;
    volatile long long* pq = pubq;
    while (true) {
      mbar_wait(ibar + 8 * k, iph);
      const int item = iring[k];
      named_bar_sync(1, 256);
      mbar_arrive(ibar + 16 + 8 * k);  // every consumer thread: each reader orders its own read
      if (item >= nitems) {
        if (threadIdx.x == kConsumerBase) {  // the publisher drains the queue and exits
          const int pubn = *reinterpret_cast<volatile int*>(base + 244);
          asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(smem_u32(base + 240)), "r"(-(pubn + 1)) : "memory");
        }
        break;
      }
      k ^= 1;
      if (k == 0) iph ^= 1;
      const bool first = item < n1;
      const Args& p = first ? fa.g1 : fa.g2;
      const int it2 = first ? item : item - n1;
      const int tile = it2 / p.NT, ntile = it2 - tile * p.NT;
      const int4 ti = p.tiles[tile];
      int* dn = first ? fa.done + tile : nullptr;
      switch (ti.z) {
        case 32:
          consumer_item<32>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, pq);
          break;
        case 64:
          consumer_item<64>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, pq);
          break;
        case 128:
          consumer_item<128>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, pq);
          break;
        case 160:
          consumer_item<160>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, pq);
          break;
        case 192:
          consumer_item<192>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, pq);
          break;
        default:
          consumer_item<256>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, pq);
          break;
      }
    }
  }
}

// ---- routing plan: per-expert tiles of 256 rows plus remainder tiles ----
// an expert's last (remainder) tile: the narrowest of 32, 64, 128 (fine: also 160, 192) and 256 rows that holds it
DEVI int rem_tile(int r, int fine) {
  if (r == 0) return 0;
  if (r <= 32) return 32;
  if (r <= 64) return 64;
  if (r <= 128) return 128;
  if (!fine) return 256;
  if (r <= 160) return 160;
  if (r <= 192) return 192;
  return 256;
}
// an expert's remainder rows as one or two tiles: without fine widths, 129..192 rows become 128 + 32/64 (cheaper than
// one 256-row tile: ~22 + 11..16 vs ~41 us per weight n-tile item)
DEVI void rem_tiles(int r, int fine, int& na, int& nb) {
  if (!fine && r > 128 && r <= 192) {
    na = 128;
    nb = rem_tile(r - 128, 0);
  } else {
    na = rem_tile(r, fine);
    nb = 0;
  }
}
// Tile list, widest tiles first (256, 192, 160, 128, 64, 32 rows: longest-processing-time order for the persistent
// kernel's work counter), each width in expert order. Each expert's rows stay contiguous in tile-row order.
DEVI void
plan_warp(const int* __restrict__ counts, int4* __restrict__ tiles, int* __restrict__ ntiles, int fine, int e) {
  constexpr int kWidths[6] = {256, 192, 160, 128, 64, 32};
  const int c = counts[e];  // one warp, lane e = expert e
  const int full = c >> 8, r = c & 255;
  int nr, nb;  // remainder tile widths (nb: second remainder tile or 0)
  rem_tiles(r, fine, nr, nb);
  const int rows = full * 256 + nr + nb;
  // cnt: [0] rows, [1 + k] this expert's tiles of width kWidths[k], [7] all its tiles
  int cnt[8];
  cnt[0] = rows;
#pragma unroll
  for (int k = 0; k < 6; ++k)
    cnt[1 + k] = (k == 0 ? full : 0) + (nr == kWidths[k]) + (nb == kWidths[k]);
  cnt[7] = full + (nr > 0) + (nb > 0);
  int incl[8];  // inclusive scans over the experts (lanes)
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    int v = cnt[k];
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int a2 = __shfl_up_sync(0xffffffffu, v, o);
      if (e >= o) v += a2;
    }
    incl[k] = v;
  }
  int base[6];  // first list position of each width
  {
    int acc = 0;
#pragma unroll
    for (int k = 0; k < 6; ++k) {
      base[k] = acc;
      acc += __shfl_sync(0xffffffffu, incl[1 + k], 31);
    }
  }
  if (e == 31) *ntiles = incl[7];
  const int r0 = incl[0] - rows;
  // 256 rows: this expert's full tiles, then a 256-row remainder
  const int p256 = base[0] + incl[1] - cnt[1];
  for (int i = 0; i < full; ++i)
    tiles[p256 + i] = make_int4(e, r0 + 256 * i, 256, 256);
  if (nr == 256) tiles[p256 + full] = make_int4(e, r0 + 256 * full, 256, r);
  // the other widths hold at most one tile of this expert: its (first) remainder, or a split remainder's second tile
#pragma unroll
  for (int k = 1; k < 6; ++k) {
    if (nr == kWidths[k]) tiles[base[k] + incl[1 + k] - 1] = make_int4(e, r0 + 256 * full, nr, nb ? nr : r);
    if (nb == kWidths[k]) tiles[base[k] + incl[1 + k] - 1] = make_int4(e, r0 + 256 * full + nr, nb, r - nr);
  }
}

// ---- scatter each token's row into its local routes' tile slots; block 0 also writes the plan ----
// x: [T, 4096] bf16, already normalized by the caller; lid/pos: [T, 8]; writes xt (tile layout); zero-fills pad rows;
// rrow[t*8+k] = row (or -1). Every block works out the expert offsets itself (one warp scan over the 32 counts), and
// block 0 also writes the tile list and the tile count for the expert kernel.
constexpr int kPadFillParts = 8;  // pad-fill blocks per expert (fewer blocks: the gather grid fits one wave at small T)
__global__ void __launch_bounds__(256, 1) moe_gather_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int* __restrict__ lid,
    const int* __restrict__ pos,
    const int* __restrict__ counts,
    uint8_t* __restrict__ xt,
    int* __restrict__ rrow,
    int T,
    int4* __restrict__ tiles,
    int* __restrict__ ntiles,
    int fine) {
  const int tok = blockIdx.x;
  const int tid = threadIdx.x;
  __shared__ int offsets[32];
  if (tid < 32) {
    const int c = counts[tid];
    const int full = c >> 8, r = c & 255;
    int nr, nb;
    rem_tiles(r, fine, nr, nb);
    const int rows = full * 256 + nr + nb;
    int v = rows;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int a2 = __shfl_up_sync(0xffffffffu, v, o);
      if (tid >= o) v += a2;
    }
    offsets[tid] = v - rows;
    if (blockIdx.x == 0) plan_warp(counts, tiles, ntiles, fine, tid);
  }
  if (tok >= T) {
    __syncthreads();
    // pad-row zero fill: block (T + e*PARTS + part) zeroes part of expert e's pad rows
    const int idx = tok - T, e = idx / kPadFillParts, part = idx % kPadFillParts;
    const int c = counts[e];
    const int full = c >> 8, r = c & 255;
    int nr, nb;
    rem_tiles(r, fine, nr, nb);
    // remainder tile(s): pad rows [used, width) of each; tile layout: 64 stage blocks of width * 128 B
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const int n = q ? nb : nr;
      if (n == 0) continue;
      const int r0 = offsets[e] + 256 * full + (q ? nr : 0);
      const int used = q ? r - nr : (r < nr ? r : nr);
      for (int lr = used + part; lr < n; lr += kPadFillParts) {
        for (int i = tid; i < 64 * 8; i += 256) {
          const int stg = i >> 3, ch = i & 7;
          *reinterpret_cast<uint4*>(xt + (size_t)r0 * 8192 + (size_t)stg * n * 128 + lr * 128 + ch * 16) =
              make_uint4(0, 0, 0, 0);
        }
      }
    }
    return;
  }
  // thread handles elements [16*tid, 16*tid+16): stage tid/4, chunks 2*(tid%4), 2*(tid%4)+1
  const uint4* src = reinterpret_cast<const uint4*>(x + (size_t)tok * 4096 + tid * 16);
  const uint4 v0 = src[0], v1 = src[1];
  // the token's routes (row base, tile rows, row in tile), worked out by 8 threads while the row load is in flight
  __shared__ long long mrow[8];
  __shared__ int mn[8], mlr[8];
  __syncwarp();
  if (tid < 8) {
    const int k = tid;
    const int l = lid[tok * 8 + k];
    if (l < 0) {
      rrow[tok * 8 + k] = -1;
      mn[k] = 0;
    } else {
      const int ps = pos[tok * 8 + k];
      const int c = counts[l];
      const int full = c >> 8, r = c & 255;
      int nr, nb;
      rem_tiles(r, fine, nr, nb);
      const int tl = ps >> 8;
      int row0 = offsets[l] + 256 * tl, lr = ps & 255, n = tl < full ? 256 : nr;
      if (tl >= full && nb && lr >= nr) {  // a split remainder's second tile
        row0 += nr;
        lr -= nr;
        n = nb;
      }
      rrow[tok * 8 + k] = row0 + lr;
      mrow[k] = (long long)row0 * 8192 + lr * 128;
      mn[k] = n;
      mlr[k] = lr;
    }
  }
  __syncthreads();
  const int stg = tid >> 2, ch0 = 2 * (tid & 3);
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int n = mn[k];
    if (n == 0) continue;
    const int lr = mlr[k];
    uint8_t* rowp = xt + mrow[k] + (size_t)stg * n * 128;
    const int sw = lr & 7;
    *reinterpret_cast<uint4*>(rowp + ((ch0 ^ sw) << 4)) = v0;
    *reinterpret_cast<uint4*>(rowp + (((ch0 + 1) ^ sw) << 4)) = v1;
  }
}

// ---- Marlin bank -> the grouped GEMM's weight blocks, once per layer call ----
// One warp writes one (expert, n-tile, k-stage) block of WBLK bytes: thread (q, g, t)'s four words (k16 steps j = 0..3)
// of 8 codes and its two scale bytes (halves 0, 1, at k16 step t). At step j that thread's Marlin word sits at word
// (4g + t) * 4 + q / 2 of the n-tile's gate-row and up-row runs of 128 words (GEMM1), or at (q / 4) * 128 +
// (4g + t) * 4 + q % 4 of its 256 words (GEMM2). So lane 4g + t loads the 16 bytes at word 4 * lane of each run and
// writes the block words of threads (q, g, t), q = 0..7: every access is a coalesced 16-byte one.
// A Marlin word holds codes of rows r and r + 8; after scatter_marlin_word they sit where a block word keeps half 0 and
// half 1. GEMM2 blocks pair the same rows, so their words copy over. A GEMM1 block pairs gate row r with up row r +
// 4096; both sit in the same half h of their words, and the other word's half h moves over.
inline constexpr int kConvertWarps = 8;

// gptq_marlin_repack's 4-bit word -> convert8's bit layout. A permutation: no code changes value or word.
DEVI uint32_t scatter_marlin_word(uint32_t w) {
  return ((w & 0x40000000u) >> 20) | ((w & 0x30003000u) >> 12) | ((w & 0x00700000u) >> 8) | ((w & 0x87008700u) >> 6) |
         ((w & 0x00800080u) >> 2) | (w & 0x08000800u) | ((w & 0x00070007u) << 6) | ((w & 0x00084008u) << 12) |
         ((w & 0x00000070u) << 24);
}

DEVI uint4 scatter_marlin_words(const uint4& v) {
  return make_uint4(
      scatter_marlin_word(v.x), scatter_marlin_word(v.y), scatter_marlin_word(v.z), scatter_marlin_word(v.w));
}

DEVI uint32_t word_at(const uint4& v, int i) {
  return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
}

DEVI uint32_t byte_at(const uint2& v, int i) {
  return ((i < 4 ? v.x : v.y) >> (8 * (i & 3))) & 0xFFu;
}

// Bits of half 0 are convert8's a0 | a2 positions, half 1's a1 | a3; a0 -> a1 is a shift by 4, a2 -> a3 a rotate.
DEVI uint32_t pair_gate_up(uint32_t gate, uint32_t up, int h) {
  if (h == 0) {
    return (gate & 0xF1E0F1E0u) | ((up & 0x81C081C0u) >> 4) | (__funnelshift_l(up, up, 4) & 0x02030203u) |
           (__funnelshift_r(up, up, 4) & 0x04000400u);
  }
  return (up & 0x0E1F0E1Fu) | ((gate & 0x081C081Cu) << 4) | (__funnelshift_r(gate, gate, 4) & 0x30203020u) |
         (__funnelshift_l(gate, gate, 4) & 0x40004000u);
}

struct ConvertArgs {
  const uint32_t* codes_a;  // [E][256][16384] Marlin words, gate rows then up rows
  const uint8_t* scales_a;  // [E][256][8192] Marlin scale bytes
  const uint32_t* codes_b;  // [E][256][8192]
  const uint8_t* scales_b;  // [E][256][4096]
  const uint8_t* lut;       // [256] Marlin scale byte -> E4M3 byte
  uint8_t* w13;             // [E][64][KS][WBLK]
  uint8_t* w2;              // [E][32][KS][WBLK]
};

// One block. GEMM1 (GATED): the gate-row run at word nt * 128 and the up-row run 4096 rows on (64 * 128 words), scale
// bytes at nt * 64 and (nt + 64) * 64. GEMM2: the halves of the 256 words at nt * 256 and of the 128 scale bytes at
// nt * 128.
// Lane's 16 bytes of a run, in convert8's bit order. A bank the decode expert kernel permuted at load
// (scatter_marlin_words) is in that order already.
template <bool SCATTERED>
DEVI uint4 load_words(const uint32_t* run, int lane) {
  const uint4 v = __ldg(reinterpret_cast<const uint4*>(run) + lane);
  return SCATTERED ? v : scatter_marlin_words(v);
}

template <bool GATED, bool SCATTERED>
DEVI void
convert_block(const uint32_t* codes, const uint8_t* srow, const uint8_t* lut, uint8_t* blk, int nt, int lane) {
  constexpr int kWords = GATED ? 16384 : 8192;
  const int run0 = GATED ? nt * 128 : nt * 256, run1 = run0 + (GATED ? 64 * 128 : 128);
  const int srun0 = GATED ? nt * 64 : nt * 128, srun1 = srun0 + (GATED ? 64 * 64 : 64);
  uint4 c0[4], c1[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    c0[j] = load_words<SCATTERED>(codes + j * kWords + run0, lane);
    c1[j] = load_words<SCATTERED>(codes + j * kWords + run1, lane);
  }
  const uint2 s0 = __ldg(reinterpret_cast<const uint2*>(srow + srun0) + (lane >> 2));
  const uint2 s1 = __ldg(reinterpret_cast<const uint2*>(srow + srun1) + (lane >> 2));
#pragma unroll
  for (int q = 0; q < 8; ++q) {
    uint32_t out[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      out[j] = GATED ? pair_gate_up(word_at(c0[j], q >> 1), word_at(c1[j], q >> 1), q & 1)
                     : word_at(q < 4 ? c0[j] : c1[j], q & 3);
    }
    const int tid = q * 32 + lane;
    *reinterpret_cast<uint4*>(blk + tid * 16) = make_uint4(out[0], out[1], out[2], out[3]);
    // Byte p of the 8 at g * 8: Marlin's scale order puts row r's byte at (r / 64) * 64 + (r % 8) * 8 + (j / 2) * 4 +
    // j % 2 + 2 * ((r / 8) % 2), j = (r / 16) % 4. GEMM1 halves read the gate and up runs, GEMM2 halves rows r, r + 8.
    const int p = GATED ? (q >> 2) * 4 + ((q >> 1) & 1) + 2 * (q & 1) : ((q & 3) >> 1) * 4 + (q & 1);
    const uint32_t b0 = byte_at(GATED || q < 4 ? s0 : s1, p);
    const uint32_t b1 = byte_at(GATED ? s1 : q < 4 ? s0 : s1, GATED ? p : p + 2);
    *reinterpret_cast<uint16_t*>(blk + 4096 + tid * 2) =
        static_cast<uint16_t>(__ldg(lut + b0) | (__ldg(lut + b1) << 8));
  }
}

template <bool SCATTERED>
__global__ void __launch_bounds__(32 * kConvertWarps) convert_bank_kernel(ConvertArgs a) {
  // n-tile fastest: the warps of one CTA read adjacent runs of the same rows.
  const int w = blockIdx.x * kConvertWarps + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  const int nt_all = w % 96, ks = (w / 96) % KS, e = w / (96 * KS);
  if (nt_all < 64) {
    convert_block<true, SCATTERED>(
        a.codes_a + (SZ(e) * 256 + ks * 4) * 16384,
        a.scales_a + (SZ(e) * 256 + ks * 4 + (lane & 3)) * 8192,
        a.lut,
        a.w13 + ((SZ(e) * 64 + nt_all) * KS + ks) * WBLK,
        nt_all,
        lane);
  } else {
    convert_block<false, SCATTERED>(
        a.codes_b + (SZ(e) * 256 + ks * 4) * 8192,
        a.scales_b + (SZ(e) * 256 + ks * 4 + (lane & 3)) * 4096,
        a.lut,
        a.w2 + ((SZ(e) * 32 + nt_all - 64) * KS + ks) * WBLK,
        nt_all - 64,
        lane);
  }
}

// One CTA per SM holds the 4-slot ring, the staging buffer and the barrier block: 219,135 B at most with alignment.
inline constexpr int kFusedSmem = 227 * 1024;
static_assert(1024 + 1023 + NSLOT * SLOT + STG_BYTES <= kFusedSmem, "ring + staging exceed the shared memory budget");
inline constexpr int kLocalExperts = 32, kTileSlack = 64, kPadRowsPerExpert = 256;

}  // namespace device::prefill_experts

using TV = tvm::ffi::TensorView;

/**
 * \brief Rewrite this rank's 32 home experts of one layer's Marlin NVFP4 bank into the grouped GEMM's weight blocks.
 *
 * \param codes_a   [E, 256, 16384] int32 gate/up words (gptq_marlin_repack, 4-bit); E >= 32
 * \param scales_a  [E, 256, 8192] Marlin scale bytes
 * \param codes_b   [E, 256, 8192] int32 down words (gptq_marlin_repack, 4-bit)
 * \param scales_b  [E, 256, 4096] Marlin scale bytes
 * \param lut       [256] uint8, Marlin scale byte -> E4M3 byte
 * \param w13       [32, 64, 64, 4608] uint8 out
 * \param w2        [32, 32, 64, 4608] uint8 out
 * \param scattered 1 when the words are in the scatter_marlin_words order (the decode expert kernel's bank)
 */
void muse_spark_prefill_convert(
    TV codes_a, TV scales_a, TV codes_b, TV scales_b, TV lut, TV w13, TV w2, int64_t scattered) {
  using namespace host;
  using namespace device::prefill_experts;
  auto E = SymbolicSize{"num_experts"};
  auto device_ = SymbolicDevice{};
  device_.set_options<kDLCUDA>();
  TensorMatcher({E, int64_t{256}, int64_t{16384}}).with_device(device_).verify(codes_a);
  TensorMatcher({E, int64_t{256}, int64_t{8192}}).with_device(device_).verify(codes_b);
  TensorMatcher({E, int64_t{256}, int64_t{8192}}).with_device(device_).verify(scales_a);
  TensorMatcher({E, int64_t{256}, int64_t{4096}}).with_device(device_).verify(scales_b);
  TensorMatcher({int64_t{256}}).with_device(device_).verify(lut);
  TensorMatcher({int64_t{kLocalExperts}, int64_t{64}, int64_t{KS}, int64_t{WBLK}}).with_device(device_).verify(w13);
  TensorMatcher({int64_t{kLocalExperts}, int64_t{32}, int64_t{KS}, int64_t{WBLK}}).with_device(device_).verify(w2);
  CHECK_HOST(E.unwrap() >= kLocalExperts) << "bank holds " << E.unwrap() << " experts, need " << kLocalExperts;
  for (const TV* t : {&codes_a, &scales_a, &codes_b, &scales_b}) {
    CHECK_HOST(reinterpret_cast<std::uintptr_t>(t->data_ptr()) % 16 == 0) << "bank tensor not 16-byte aligned";
  }
  ConvertArgs a;
  a.codes_a = static_cast<const uint32_t*>(codes_a.data_ptr());
  a.scales_a = static_cast<const uint8_t*>(scales_a.data_ptr());
  a.codes_b = static_cast<const uint32_t*>(codes_b.data_ptr());
  a.scales_b = static_cast<const uint8_t*>(scales_b.data_ptr());
  a.lut = static_cast<const uint8_t*>(lut.data_ptr());
  a.w13 = static_cast<uint8_t*>(w13.data_ptr());
  a.w2 = static_cast<uint8_t*>(w2.data_ptr());
  static_assert(kLocalExperts * 96 * KS % kConvertWarps == 0, "one warp per weight block");
  const auto kernel = scattered != 0 ? &convert_bank_kernel<true> : &convert_bank_kernel<false>;
  LaunchKernel(
      static_cast<unsigned int>(kLocalExperts * 96 * KS / kConvertWarps), 32u * kConvertWarps, device_.unwrap())(
      kernel, a);
}

/**
 * \brief Plan the token tiles and scatter each token's row into its local routes' tile rows.
 *
 * \param x        [T, 4096] bf16 pre-expert-norm output
 * \param lid      [T, 8] int32 local expert of each route, -1 if not on this rank
 * \param pos      [T, 8] int32 rank of each local route among its expert's routes
 * \param counts   [32] int32 routes per local expert
 * \param xt       [rows, 4096] bf16 out, tile layout; rows >= T * 8 + 32 * 256
 * \param rrow     [T, 8] int32 out: each route's row in xt, -1 if not local
 * \param tiles    [max tiles, 4] int32 out: (expert, first row, tile rows, real rows), widest first; max tiles >=
 *                 T * 8 / 32 + 64
 * \param ntiles   [1] int32 out
 * \param fine     1: remainder tiles of 160 and 192 rows as well (from 2048 tokens), 0: 32, 64, 128 or 256 only
 */
void muse_spark_prefill_gather(TV x, TV lid, TV pos, TV counts, TV xt, TV rrow, TV tiles, TV ntiles, int64_t fine) {
  using namespace host;
  using namespace device::prefill_experts;
  auto T = SymbolicSize{"num_tokens"};
  auto R = SymbolicSize{"padded_rows"};
  auto M = SymbolicSize{"max_tiles"};
  auto device_ = SymbolicDevice{};
  device_.set_options<kDLCUDA>();
  TensorMatcher({T, int64_t{4096}}).with_dtype<bf16_t>().with_device(device_).verify(x);
  TensorMatcher({R, int64_t{4096}}).with_dtype<bf16_t>().with_device(device_).verify(xt);
  TensorMatcher({T, int64_t{8}}).with_dtype<int32_t>().with_device(device_).verify(lid).verify(pos).verify(rrow);
  TensorMatcher({int64_t{kLocalExperts}}).with_dtype<int32_t>().with_device(device_).verify(counts);
  TensorMatcher({M, int64_t{4}}).with_dtype<int32_t>().with_device(device_).verify(tiles);
  TensorMatcher({int64_t{1}}).with_dtype<int32_t>().with_device(device_).verify(ntiles);
  const int64_t num_tokens = T.unwrap();
  CHECK_HOST(num_tokens >= 1) << "no tokens";
  CHECK_HOST(R.unwrap() >= num_tokens * 8 + kLocalExperts * kPadRowsPerExpert) << "xt too small";
  CHECK_HOST(M.unwrap() >= num_tokens * 8 / 32 + kTileSlack) << "tile list too small";
  LaunchKernel(static_cast<unsigned int>(num_tokens + kLocalExperts * kPadFillParts), 256u, device_.unwrap())(
      moe_gather_kernel,
      static_cast<const __nv_bfloat16*>(x.data_ptr()),
      static_cast<const int*>(lid.data_ptr()),
      static_cast<const int*>(pos.data_ptr()),
      static_cast<const int*>(counts.data_ptr()),
      static_cast<uint8_t*>(xt.data_ptr()),
      static_cast<int*>(rrow.data_ptr()),
      static_cast<int>(num_tokens),
      static_cast<int4*>(tiles.data_ptr()),
      static_cast<int*>(ntiles.data_ptr()),
      static_cast<int>(fine != 0));
}

/**
 * \brief Both expert GEMMs over the planned tiles: inter = SwiGLU(W13 x), y = W2 inter, rows in xt's order.
 *
 * \param w13    [32, 64, 64, 4608] uint8 weight blocks (muse_spark_prefill_convert)
 * \param w2     [32, 32, 64, 4608] uint8 weight blocks
 * \param xt     [rows, 4096] bf16 tile layout (muse_spark_prefill_gather)
 * \param inter  [rows, 4096] bf16 workspace, tile layout
 * \param y      [rows, 4096] bf16 out, row-major
 * \param tiles  [max tiles, 4] int32 plan
 * \param ntiles [1] int32
 * \param gs13   [32] fp32 gate/up global scale per expert
 * \param gs2    [32] fp32 down global scale per expert
 * \param work   [1 + max tiles] int32, zero: the work counter, then GEMM1 n-tiles done per tile
 *
 * Handles every tile width the planner produces (32, 64, 128, 160, 192, 256 rows).
 */
void muse_spark_prefill_experts(TV w13, TV w2, TV xt, TV inter, TV y, TV tiles, TV ntiles, TV gs13, TV gs2, TV work) {
  using namespace host;
  using namespace device::prefill_experts;
  auto R = SymbolicSize{"padded_rows"};
  auto M = SymbolicSize{"max_tiles"};
  auto device_ = SymbolicDevice{};
  device_.set_options<kDLCUDA>();
  TensorMatcher({int64_t{kLocalExperts}, int64_t{64}, int64_t{KS}, int64_t{WBLK}}).with_device(device_).verify(w13);
  TensorMatcher({int64_t{kLocalExperts}, int64_t{32}, int64_t{KS}, int64_t{WBLK}}).with_device(device_).verify(w2);
  TensorMatcher({R, int64_t{4096}}).with_dtype<bf16_t>().with_device(device_).verify(xt).verify(inter).verify(y);
  TensorMatcher({M, int64_t{4}}).with_dtype<int32_t>().with_device(device_).verify(tiles);
  TensorMatcher({int64_t{1}}).with_dtype<int32_t>().with_device(device_).verify(ntiles);
  TensorMatcher({int64_t{kLocalExperts}}).with_dtype<fp32_t>().with_device(device_).verify(gs13).verify(gs2);
  CHECK_HOST(work.size(0) >= 1 + M.unwrap()) << "work buffer too small";
  const DLDevice device = device_.unwrap();
  const auto make_args = [&](const TV& w, const TV& in, const TV& gs, const TV& out, int nt) {
    Args a{};
    a.wrep = static_cast<const uint8_t*>(w.data_ptr());
    a.xt = static_cast<const uint8_t*>(in.data_ptr());
    a.tiles = static_cast<const int4*>(tiles.data_ptr());
    a.ntiles = static_cast<const int*>(ntiles.data_ptr());
    a.gscale = static_cast<const float*>(gs.data_ptr());
    a.out = static_cast<uint8_t*>(out.data_ptr());
    a.NT = nt;
    a.counter = static_cast<int*>(work.data_ptr());
    a.mul16 = 16u;
    a.mul64 = 64u;
    return a;
  };
  FusedArgs fa{};
  fa.g1 = make_args(w13, xt, gs13, inter, 64);
  fa.g2 = make_args(w2, inter, gs2, y, 32);
  fa.done = static_cast<int*>(work.data_ptr()) + 1;
  const auto grid = runtime::get_sm_count(device.device_id);
  const auto kernel = moe_fused_persistent;
  RuntimeDeviceCheck(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kFusedSmem));
  LaunchKernel(static_cast<unsigned int>(grid), static_cast<unsigned int>(kFusedThreads), device, kFusedSmem)(
      kernel, fa);
}

}  // namespace sglang

#undef SZ
#undef DEVI
