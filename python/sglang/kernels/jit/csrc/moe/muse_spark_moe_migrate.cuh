// Per-forward expert migration for the moe_w4a16 heavy path; see sglang/srt/layers/muse_spark/muse_spark_moe_w4a16.py.
#pragma once

#include <sgl_kernel/utils.cuh>

#include <sgl_kernel/distributed/ptx.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdio>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {
constexpr int ME = 32;

__device__ void wait_for(const int* a, int t) {
  uint64_t t0, now;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
  while ((int)sglang::device::ptx::load_acquire_sys(reinterpret_cast<const uint32_t*>(a)) < t) {
    __nanosleep(128);
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    if (now - t0 > 60000000000ull) {
      printf("moe_w4a16 expert migration: no peer progress in 60 s\n");
      __trap();
    }
  }
}

__global__ void pull_kernel(
    const int64_t* pw13,
    const int64_t* pw2,
    const int64_t* pgs13,
    const int64_t* pgs2,
    const int* sexp,
    uint4* w13,
    uint4* w2,
    float* gs13,
    float* gs2,
    int64_t u13,
    int64_t u2) {
  const int s = blockIdx.y, e = sexp[s];
  if (e < 0) return;
  const int d = e / ME, j = e % ME;
  const uint4* a = reinterpret_cast<const uint4*>(pw13[d]) + j * u13;
  const uint4* b = reinterpret_cast<const uint4*>(pw2[d]) + j * u2;
  const int64_t step = (int64_t)gridDim.x * blockDim.x, i0 = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
#pragma unroll 4
  for (int64_t i = i0; i < u13; i += step)
    w13[s * u13 + i] = a[i];
#pragma unroll 4
  for (int64_t i = i0; i < u2; i += step)
    w2[s * u2 + i] = b[i];
  if (i0 == 0) {
    gs13[s] = reinterpret_cast<const float*>(pgs13[d])[j];
    gs2[s] = reinterpret_cast<const float*>(pgs2[d])[j];
  }
}

__global__ void push_kernel(
    const uint4* xym,
    const int* tabm,
    const int* sexp,
    const int* off,
    const int64_t* pret,
    const int64_t* parr,
    const int* arr,
    int dn,
    int nch,
    int rw) {
  const int k = blockIdx.x, s = blockIdx.y, e = sexp[s];
  if (e < 0) return;
  const int c = tabm[s], first = tabm[ME + s], ch = (c + nch - 1) / nch;
  const int r0 = min(c, k * ch), r1 = min(c, r0 + ch), d = e / ME;
  if (threadIdx.x == 0) {
    const int t = arr[dn];
    wait_for(reinterpret_cast<const int*>(parr[d]) + dn, t);
  }
  __syncthreads();
  const uint4* src = xym + (int64_t)first * rw;
  uint4* dst = reinterpret_cast<uint4*>(pret[d]) + (int64_t)off[e] * rw;
  for (int64_t i = (int64_t)r0 * rw + threadIdx.x; i < (int64_t)r1 * rw; i += blockDim.x)
    sglang::device::ptx::st_relaxed_16B(src[i], dst, i);
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x == 0) atomicAdd_system(reinterpret_cast<int*>(parr[d]) + e * nch + k, 1);
}

__global__ void land_kernel(
    uint4* xy,
    const int* tab,
    const int* recv,
    const int* off,
    const uint4* ret,
    const int* arr,
    int* expv,
    int lo,
    int nch,
    int rw) {
  const int k = blockIdx.x, j = blockIdx.y, e = lo + j;
  if (recv[e] < 0) return;
  const int c = tab[j], first = tab[ME + j], ch = (c + nch - 1) / nch;
  const int r0 = min(c, k * ch), r1 = min(c, r0 + ch);
  if (threadIdx.x == 0) {
    const int t = expv[e * nch + k] + 1;
    wait_for(arr + e * nch + k, t);
    expv[e * nch + k] = t;
  }
  __syncthreads();
  const uint4* src = ret + (int64_t)off[e] * rw;
  uint4* dst = xy + (int64_t)first * rw;
  for (int64_t i = (int64_t)r0 * rw + threadIdx.x; i < (int64_t)r1 * rw; i += blockDim.x)
    sglang::device::ptx::ld_relaxed_16B(dst[i], src, i);
}

__global__ void done_kernel(int* done) {
  asm volatile("st.release.sys.global.b32 [%0], %1;\n" ::"l"(done), "r"(*done + 1) : "memory");
}

}  // namespace

void moe_migr_pull(
    tvm::ffi::TensorView peers,
    tvm::ffi::TensorView sexp,
    tvm::ffi::TensorView w13,
    tvm::ffi::TensorView w2,
    tvm::ffi::TensorView gs13,
    tvm::ffi::TensorView gs2) {
  const int64_t* pp = (const int64_t*)peers.data_ptr();
  const int r = (int)peers.size(1);
  pull_kernel<<<dim3(64, (unsigned)sexp.size(0)), 512, 0, sglang::host::LaunchKernel::resolve_device(w13.device())>>>(
      pp,
      pp + r,
      pp + 2 * r,
      pp + 3 * r,
      (const int*)sexp.data_ptr(),
      (uint4*)w13.data_ptr(),
      (uint4*)w2.data_ptr(),
      (float*)gs13.data_ptr(),
      (float*)gs2.data_ptr(),
      w13.numel() / w13.size(0) / 16,
      w2.numel() / w2.size(0) / 16);
}

void moe_migr_push(
    tvm::ffi::TensorView xym,
    tvm::ffi::TensorView tabm,
    tvm::ffi::TensorView sexp,
    tvm::ffi::TensorView gplan,
    tvm::ffi::TensorView peers,
    tvm::ffi::TensorView arr,
    int64_t nch) {
  const int64_t* pp = (const int64_t*)peers.data_ptr();
  const int r = (int)peers.size(1);
  push_kernel<<<
      dim3((unsigned)nch, (unsigned)sexp.size(0)),
      512,
      0,
      sglang::host::LaunchKernel::resolve_device(xym.device())>>>(
      (const uint4*)xym.data_ptr(),
      (const int*)tabm.data_ptr(),
      (const int*)sexp.data_ptr(),
      (const int*)gplan.data_ptr() + 2 * (gplan.size(0) / 3),
      pp,
      pp + r,
      (const int*)arr.data_ptr(),
      (int)arr.size(0) - 1,
      (int)nch,
      (int)(xym.size(1) * 2 / 16));
}

void moe_migr_land(
    tvm::ffi::TensorView xy,
    tvm::ffi::TensorView tab,
    tvm::ffi::TensorView gplan,
    tvm::ffi::TensorView ret,
    tvm::ffi::TensorView arr,
    tvm::ffi::TensorView expv,
    int64_t lo,
    int64_t nch) {
  const int* g = (const int*)gplan.data_ptr();
  const cudaStream_t st = sglang::host::LaunchKernel::resolve_device(xy.device());
  land_kernel<<<dim3((unsigned)nch, ME), 512, 0, st>>>(
      (uint4*)xy.data_ptr(),
      (const int*)tab.data_ptr(),
      g,
      g + 2 * (gplan.size(0) / 3),
      (const uint4*)ret.data_ptr(),
      (const int*)arr.data_ptr(),
      (int*)expv.data_ptr(),
      (int)lo,
      (int)nch,
      (int)(xy.size(1) * 2 / 16));
  done_kernel<<<1, 1, 0, st>>>((int*)arr.data_ptr() + arr.size(0) - 1);
}
