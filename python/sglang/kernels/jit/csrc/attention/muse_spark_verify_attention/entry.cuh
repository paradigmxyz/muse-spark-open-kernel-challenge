/* Derived from muse_attention_decode.py (https://github.com/vjeux/okc-2026 @ f35a41ee1c13e316dabbf772830d47b23b453393,
author: vjeux), licensed under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0).
Modified: verify blocks only, native Hopper FP8 wgmma, integration with SGLang's JIT build. Redistributed under the same license. */

// JIT entry for the Muse Spark verify-block attention. Shapes, strides and alignment are checked by the Python caller.
#pragma once

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include "kernel.cuh"

namespace sglang {

void muse_spark_verify_attention_dispatch(
    tvm::ffi::TensorView qkv, tvm::ffi::TensorView seq_lens, tvm::ffi::TensorView cache_loc, tvm::ffi::TensorView k_cache,
    tvm::ffi::TensorView v_cache, tvm::ffi::TensorView page_table, tvm::ffi::TensorView k_scale, tvm::ffi::TensorView v_scale,
    tvm::ffi::TensorView inv_freq, tvm::ffi::TensorView out, tvm::ffi::TensorView ws_acc, tvm::ffi::TensorView ws_l,
    tvm::ffi::TensorView ws_cnt, int64_t B, int64_t Hq, int64_t Hkv, int64_t P, int64_t max_pages, int64_t window, int64_t rope,
    int64_t n_splits, int64_t flat, int64_t nc, double scale_log2, int64_t coop, int64_t ld_qkv,
    int64_t off32, int64_t cuda_stream) {
  Params p;
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.seq_lens = reinterpret_cast<const int*>(seq_lens.data_ptr());
  p.cache_loc = reinterpret_cast<const int64_t*>(cache_loc.data_ptr());
  p.k_cache = reinterpret_cast<uint8_t*>(k_cache.data_ptr());
  p.v_cache = reinterpret_cast<uint8_t*>(v_cache.data_ptr());
  p.page_table = reinterpret_cast<const int*>(page_table.data_ptr());
  p.k_scale = reinterpret_cast<const float*>(k_scale.data_ptr());
  p.v_scale = reinterpret_cast<const float*>(v_scale.data_ptr());
  p.inv_freq = reinterpret_cast<const float*>(inv_freq.data_ptr());
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.ws_acc = reinterpret_cast<float*>(ws_acc.data_ptr());
  p.ws_l = reinterpret_cast<float*>(ws_l.data_ptr());
  p.ws_cnt = reinterpret_cast<int*>(ws_cnt.data_ptr());
  p.B = (int)B; p.Hq = (int)Hq; p.Hkv = (int)Hkv; p.P = (int)P;
  p.lp = 0;
  while ((1 << p.lp) < P) ++p.lp;
  p.max_pages = (int)max_pages;
  p.window = (int)window; p.rope = (int)rope; p.n_splits = (int)n_splits; p.flat = (int)flat; p.nc = (int)nc;
  p.ns_magic = (n_splits >= 2 && n_splits <= 1024) ? (unsigned)(((1ull << 32) + (uint64_t)n_splits - 1) / (uint64_t)n_splits) : 0u;
  p.dbg = nullptr;
  p.cs = 0; p.ncl = 1;
  p.ld_qkv = (int)ld_qkv;
  p.row_bytes = (int)(Hkv * 64);
  p.lrb = 0;
  while ((1 << p.lrb) < p.row_bytes) ++p.lrb;
  p.off32 = (int)off32;
  p.scale_log2 = (float)scale_log2;
  p.coop = (int)coop;
  launch<8>(p, dim3((unsigned)n_splits, flat ? 1u : (unsigned)B, (unsigned)(Hkv / 2)),
            reinterpret_cast<cudaStream_t>(cuda_stream));
}

int64_t muse_spark_verify_attention_check_error() {
  cudaError_t e1 = cudaGetLastError();
  cudaError_t e2 = cudaDeviceSynchronize();
  cudaError_t e3 = cudaGetLastError();
  if (e1 != cudaSuccess) return (int64_t)e1;
  if (e2 != cudaSuccess) return (int64_t)e2;
  return (int64_t)e3;
}

}  // namespace sglang
