#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#define CUTE_SM90_EXTENDED_MMA_SHAPES_ENABLED
#include <cuda/ptx>
#include <cute/arch/copy_sm90.hpp>
#include <cute/arch/mma_sm90.hpp>
#include <cutlass/arch/reg_reconfig.h>
#include <cutlass/cuda_host_adapter.hpp>

#include <cuda.h>
#include <cudaTypedefs.h>
#include <utility>

namespace sglang {

using host::LaunchKernel, host::RuntimeCheck, host::RuntimeDeviceCheck, host::is_type;

using Tensor = tvm::ffi::TensorView;
using u8 = unsigned char;
using u32 = unsigned;
using u64 = unsigned long long;
using bf16 = __nv_bfloat16;
using bf162 = __nv_bfloat162;

template <typename T>
inline T* dp(const Tensor& t) {
  return static_cast<T*>(t.data_ptr());
}
inline bool contig(const Tensor& t) {
  return t.IsContiguous();
}
inline bool t_u8(const Tensor& t) {
  return is_type<uint8_t>(t.dtype());
}
inline bool t_i32(const Tensor& t) {
  return is_type<int32_t>(t.dtype());
}
inline bool t_f32(const Tensor& t) {
  return is_type<float>(t.dtype());
}
inline bool t_b16(const Tensor& t) {
  return is_type<bf16_t>(t.dtype());
}

// 2D map with a 128-byte swizzle: the shared-memory tiles it fills must be read with that swizzle.
inline CUtensorMap tmap_2d(void* p, CUtensorMapDataType dt, u64 d0, u64 d1, u64 sb, u32 b0, u32 b1) {
  CUtensorMap m;
  const cuuint64_t dims[2] = {d0, d1}, strides[1] = {sb};
  const cuuint32_t box[2] = {b0, b1}, es[2] = {1, 1};
  RuntimeCheck(
      cutlass::call_cuTensorMapEncodeTiled(
          &m,
          dt,
          2,
          p,
          dims,
          strides,
          box,
          es,
          CU_TENSOR_MAP_INTERLEAVE_NONE,
          CU_TENSOR_MAP_SWIZZLE_128B,
          CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
          CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS,
      "cuTensorMapEncodeTiled failed");
  return m;
}

namespace hop {
#define DINL __device__ __forceinline__

template <class T>
DINL T load_vec(const void* p) {
  return *static_cast<const T*>(p);
}
template <class T>
DINL void store_vec(void* p, T v) {
  *static_cast<T*>(p) = v;
}

DINL u32 smem_u32(const void* p) {
  return (u32)__cvta_generic_to_shared(p);
}
template <class T = void>
DINL T* smem_ptr(u32 addr) {
  return reinterpret_cast<T*>(__cvta_shared_to_generic(addr));
}

DINL void mbar_init(u32 bar, u32 count) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(bar), "r"(count));
}
template <int N>
DINL void mbar_init_ring(u32 bar, u32 consumers, u32 producers = 1) {
  const u32 slot = threadIdx.x;
  if (slot < N) {
    mbar_init(bar + slot * 8, producers);
    mbar_init(bar + (N + slot) * 8, consumers);
  }
}
DINL void mbar_arrive(u32 bar) {
  asm volatile("mbarrier.arrive.shared.b64 _, [%0];" ::"r"(bar) : "memory");
}
DINL void mbar_expect_tx(u32 bar, u32 bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
template <u32 SLEEP = 0>
DINL void mbar_wait(u32 bar, u32 phase) {
  if constexpr (SLEEP) {
    while (!cuda::ptx::mbarrier_try_wait_parity(smem_ptr<uint64_t>(bar), phase, SLEEP)) {
    }
  } else {
    asm volatile(
        "{\n.reg .pred p;\nWAIT_%=:\n"
        "mbarrier.try_wait.parity.shared.b64 p, [%0], %1;\n"
        "@!p bra WAIT_%=;\n}\n" ::"r"(bar),
        "r"(phase)
        : "memory");
  }
}
DINL void bulk_g2s(u32 sdst, const void* gsrc, u32 bytes, u32 bar, bool k = 0) {
#ifdef PGN_WSET
  u64 pol;
  if (k)
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
  else
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0], [%1], %2, [%3], %4;" ::"r"(sdst),
      "l"(gsrc),
      "r"(bytes),
      "r"(bar),
      "l"(pol)
      : "memory");
#else
  cute::SM90_BULK_COPY_G2S::copy(gsrc, smem_ptr<uint64_t>(bar), smem_ptr(sdst), bytes);
#endif
}
DINL void tma_load_2d(u32 sdst, const void* tmap, u32 bar, int c0, int c1) {
  const int32_t coords[2] = {c0, c1};
  cuda::ptx::cp_async_bulk_tensor(
      cuda::ptx::space_cluster, cuda::ptx::space_global, smem_ptr(sdst), tmap, coords, smem_ptr<uint64_t>(bar));
}
DINL void mc_st16(char* mc, const uint4& v) {
  asm volatile(
      "multimem.st.weak.global.v4.f32 [%4], {%0, %1, %2, %3};" ::"r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(mc)
      : "memory");
}
DINL void bulk_s2g(void* gdst, u32 ssrc, u32 bytes) {
  cute::SM90_BULK_COPY_S2G::copy(smem_ptr(ssrc), gdst, bytes);
}
DINL void bulk_commit() {
  asm volatile("cp.async.bulk.commit_group;" ::: "memory");
}
DINL void bulk_wait_read0() {
  asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
}
DINL void bulk_wait0() {
  asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
}
DINL void fence_proxy_async() {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}
DINL void named_bar_sync(int id, int n) {
  asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory");
}
// stmatrix writes 16-byte rows: addr must be 16-byte aligned.
template <bool Transposed, size_t N>
DINL void stsm(u32 addr, const u32 (&regs)[N]) {
  auto* dst = reinterpret_cast<cute::uint128_t*>(__cvta_shared_to_generic(addr));
  asm volatile("" ::: "memory");
  if constexpr (Transposed)
    cute::copy_stsm_trans(&regs, dst);
  else
    cute::copy_stsm(&regs, dst);
  asm volatile("" ::: "memory");
}

template <class T, int N, int K, size_t... I>
DINL void wgmma_rs(float* d, u32* a, u64 db, int accum, std::index_sequence<I...>) {
  using Op =
      decltype(cute::SM90::GMMA::rs_op_selector<T, T, float, cute::Shape<cute::_64, cute::Int<N>, cute::Int<K>>>());
  Op::fma(a[0], a[1], a[2], a[3], db, d[I]..., static_cast<cute::SM90::GMMA::ScaleOut>(accum));
#pragma unroll
  for (int i = 0; i < 4; ++i)
    asm volatile("" : "+r"(a[i]));
}
template <class T, int N, int K>
DINL void wgmma_rs(float* d, u32* a, u64 db, int accum) {
  wgmma_rs<T, N, K>(d, a, db, accum, std::make_index_sequence<N / 2>{});
}

DINL void fence_u(u32& x) {
  asm volatile("" : "+r"(x));
}
DINL void fence_bank(u32* b, int n = 16) {
#pragma unroll
  for (int i = 0; i < n; i++)
    fence_u(b[i]);
}
DINL void fence_acc(float* d, int n) {
#pragma unroll
  for (int i = 0; i < n; i++)
    asm volatile("" : "+f"(d[i]));
}

DINL bf162 u32b2(u32 v) {
  return *reinterpret_cast<bf162*>(&v);
}
DINL u32 b2u32(bf162 v) {
  return *reinterpret_cast<u32*>(&v);
}
DINL float2 u32f2(u32 v) {
  return __bfloat1622float2(u32b2(v));
}
}  // namespace hop

}  // namespace sglang
