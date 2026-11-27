// Muse Spark NVFP4 routed experts on Hopper: geometry and helpers shared by moe_pf2.cuh (expert kernel) and
// moe_pf2_glue.cuh (route map, gather, combine, repack), which are built as two JIT modules.
//
// Derived from the Muse Spark kernel-challenge prefill layer (kernels/muse_prefill_layer.py of
// keell0renz/muse-open-kernel-challenge, commit 8e30e1b), Apache License 2.0. Upstream notices, verbatim:
// Copyright 2026 team keell0renz (Bohdan Agarkov)
// Copyright 2026 alygg77
// clang-format off
// Portions Copyright vjeux, from https://github.com/vjeux/okc-2026 (commit f35a41e), licensed under the Apache License 2.0.
// clang-format on
// Submitted by alygg77 under the Apache License 2.0 with this notice retained.
//
// modifications Copyright (c) 2026 apNV (pf2 MoE kernel by Juho Marttila), Apache License 2.0.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <cuda_bf16.h>

namespace sglang {

namespace muse_pf2 {

constexpr int kHidden = 4096;  // expert input and output width (GEMM1 K, GEMM2 N)
constexpr int kTopK = 8;
constexpr int kLocalExperts = 32;
constexpr int kKBlocks = 64;      // K = 4096 in k-blocks of 64
constexpr int kRowBytes = 8192;   // one bf16 row of 4096
constexpr int kCodeBytes = 4096;  // codes of one (n-tile, k-block): 128 rows x 64 e2m1
constexpr int kScaleBytes = 512;  // e4m3 block scales of one (n-tile, k-block): 128 rows x 4
constexpr int kWeightBytes = kCodeBytes + kScaleBytes;
constexpr int kGemm1NTiles = 64;  // 8192 gate/up rows / 128
constexpr int kGemm2NTiles = 32;  // 4096 output rows / 128

// Lets the next launch start, then waits for the previous one: every kernel here reads its predecessor's output.
SGL_DEVICE void pdl_launch_dependents() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
SGL_DEVICE void pdl_wait() {
  asm volatile("griddepcontrol.wait;" ::: "memory");
}
SGL_DEVICE void pdl_enter() {
  pdl_launch_dependents();
  pdl_wait();
}

SGL_DEVICE uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

SGL_DEVICE uint32_t bf162_u32(__nv_bfloat162 v) {
  return *reinterpret_cast<uint32_t*>(&v);
}
SGL_DEVICE __nv_bfloat162 u32_bf162(uint32_t v) {
  return *reinterpret_cast<__nv_bfloat162*>(&v);
}

}  // namespace muse_pf2

}  // namespace sglang
