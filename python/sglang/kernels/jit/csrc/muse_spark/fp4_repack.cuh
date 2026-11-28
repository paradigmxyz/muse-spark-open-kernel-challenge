#pragma once

#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cuda_runtime.h>
#include <stdint.h>

namespace sglang {
using u8 = uint8_t;
using u32 = uint32_t;
using u64 = uint64_t;
using i64 = int64_t;
using View = tvm::ffi::TensorView;
}  // namespace sglang

namespace sglang::muse_spark_fp4 {

constexpr u32 kKeep = 0x81C081C0u;

__host__ __device__ inline u32 repack(u32 d) {
	return ((d & 0x08000000u) >> 22) | ((d & 0x00800000u) >> 21) | ((d & 0xC000C000u) >> 14) | ((d & 0x30003000u) >> 9) |
				 ((d & 0x07000700u) << 4) | ((d & 0x00700070u) << 5) | ((d & 0x00070007u) << 6) | ((d & 0x00000800u) << 10) |
				 ((d & 0x00000080u) << 11) | ((d & 0x00080008u) << 12);
}
__host__ __device__ inline u32 unrepack(u32 s) {
	return ((s & 0x80008000u) >> 12) | ((s & 0x00040000u) >> 11) | ((s & 0x00200000u) >> 10) | ((s & 0x01C001C0u) >> 6) |
				 ((s & 0x0E000E00u) >> 5) | ((s & 0x70007000u) >> 4) | ((s & 0x00180018u) << 9) | ((s & 0x00030003u) << 14) |
				 ((s & 0x00000004u) << 21) | ((s & 0x00000020u) << 22);
}

__device__ __forceinline__ void dec(u32 s, u32& r0, u32& r1, u32& r2, u32& r3) {
	r0 = s & kKeep;
	r1 = __funnelshift_r(s, s, 3) & kKeep;
	r2 = __funnelshift_r(s, s, 6) & kKeep;
	r3 = ((s & 0x001B001Bu) * 0x4108u) & kKeep;
}

__device__ __forceinline__ u32 marlin_fp4x2(u32 q) {
	return (q & 0x80008000u) | ((q & 0x70007000u) >> 6);
}

// Every word through repack, unrepack and dec vs Marlin's decode; adds the mismatch count.
__global__ void check_kernel(unsigned long long* bad) {
	unsigned long long n = 0;
	const u64 step = (u64)gridDim.x * blockDim.x;
	for (u64 i = blockIdx.x * (u64)blockDim.x + threadIdx.x; i < (1ull << 32); i += step) {
		const u32 d = (u32)i, s = repack(d);
		u32 r0, r1, r2, r3;
		dec(s, r0, r1, r2, r3);
		n += (unrepack(s) != d) | (r0 != marlin_fp4x2(d << 12)) | (r1 != marlin_fp4x2(d << 8)) |
				 (r2 != marlin_fp4x2(d << 4)) | (r3 != marlin_fp4x2(d));
	}
	if (n) atomicAdd(bad, n);
}

// A start-up check, synchronously (before any capture): launch(bad) on a zeroed device counter; returns its count.
template <typename T, typename F>
inline T device_check_count(F launch) {
	T* bad = nullptr;
	T host_bad = 0;
	host::RuntimeDeviceCheck(cudaMalloc(&bad, sizeof(T)));
	host::RuntimeDeviceCheck(cudaMemset(bad, 0, sizeof(T)));
	launch(bad);
	host::RuntimeDeviceCheck(cudaGetLastError());
	host::RuntimeDeviceCheck(cudaMemcpy(&host_bad, bad, sizeof(T), cudaMemcpyDeviceToHost));
	host::RuntimeDeviceCheck(cudaFree(bad));
	return host_bad;
}

inline i64 self_test() {
	return (i64)device_check_count<unsigned long long>([](unsigned long long* bad) { check_kernel<<<1056, 256>>>(bad); });
}

__host__ __device__ constexpr int kperm_pos(int c) {
	return (c & ~63) | (((c >> 2) & 3) << 4) | (((c >> 4) & 3) << 1) | (c & 1) | (((c >> 1) & 1) << 3);
}
__host__ __device__ constexpr int kperm_inv(int p) {
	return (p & ~63) | (((p >> 1) & 3) << 4) | (((p >> 4) & 3) << 2) | (((p >> 3) & 1) << 1) | (p & 1);
}

__device__ __forceinline__ void kperm_vec(const u32* src, uint4* dst, i64 v) {
	const u32* s = src + 4 * (v & ~7) + (v & 7);
	dst[v] = make_uint4(s[0], s[8], s[16], s[24]);
}

__device__ __forceinline__ void kperm_scale_block(uint4* s, int dir) {
	u8 a[64], o[64];
#pragma unroll
	for (int j = 0; j < 4; ++j)
		*(uint4*)(a + 16 * j) = s[j];
#pragma unroll
	for (int b = 0; b < 64; ++b) {
		const int j8 = b & 7, r = 16 * ((j8 & 1) + 2 * (j8 >> 2)) + (b >> 3) + 8 * ((j8 >> 1) & 1);
		const int r0 = dir ? kperm_inv(r) : kperm_pos(r);
		o[b] = a[8 * (r0 & 7) + ((r0 >> 4) & 1) + (((r0 >> 3) & 1) << 1) + ((r0 >> 5) << 2)];
	}
#pragma unroll
	for (int j = 0; j < 4; ++j)
		s[j] = *(const uint4*)(o + 16 * j);
}

__global__ void __launch_bounds__(128)
		kperm_kernel(u32* w, i64 tiles, int wrow, int dir, int rows, uint4* s, i64 blocks, int cb) {
	const int x = threadIdx.x;
	if (blockIdx.x >= cb) {
		const i64 step = (i64)(gridDim.x - cb) * 128;
		for (i64 i = (blockIdx.x - cb) * (i64)128 + x; i < blocks; i += step)
			kperm_scale_block(s + 4 * i, dir);
		return;
	}
	__shared__ u32 t4[4][128];
	const int nb = wrow >> 7, g = x >> 4, t = (x >> 2) & 3, rg = x & 3;
	for (i64 i = blockIdx.x; i < tiles; i += cb) {
		u32* base = w + (i / nb) * 4 * (i64)wrow + (i % nb) * 128 + x;
		__syncthreads();
#pragma unroll
		for (int l = 0; l < 4; ++l)
			t4[l][x] = dir ? base[l * wrow] : unrepack(base[l * wrow]);
		__syncthreads();
#pragma unroll
		for (int l = 0; l < 4; ++l) {
			u32 o = 0;
#pragma unroll
			for (int n = 0; n < 8; ++n) {
				int r = 16 * rg + g + 8 * ((n >> 1) & 1), k = 16 * l + 2 * t + (n >> 2) + 8 * (n & 1);
				if (rows) r = dir ? kperm_inv(r) : kperm_pos(r);
				k = dir ? kperm_inv(k) : kperm_pos(k);
				const int kk = k & 15, n0 = (kk >> 3) | (((r >> 3) & 1) << 1) | ((kk & 1) << 2);
				o |= ((t4[k >> 4][16 * (r & 7) + 4 * (kk >> 1 & 3) + (r >> 4)] >> (4 * n0)) & 15u) << (4 * n);
			}
			base[l * wrow] = dir ? repack(o) : o;
		}
	}
}

inline void kperm_bank(const View words, const View scales, i64 dir, i64 rows) {
	const i64 wrow = words.shape()[words.ndim() - 1];
	host::RuntimeCheck(
			words.device().device_type == kDLCUDA && words.is_contiguous() && host::dtype_bytes(words.dtype()) == 4 &&
					wrow % 128 == 0 && (words.numel() / wrow) % 4 == 0 && scales.is_contiguous() &&
					scales.numel() * host::dtype_bytes(scales.dtype()) * 2 == words.numel(),
			"kperm_bank: bank, scales");
	constexpr int cb = 2048;
	const i64 tiles = words.numel() / (4 * wrow) * (wrow / 128), blocks = rows ? words.numel() / 128 : 0;
	auto* const w = (u32*)words.data_ptr();
	auto* const s = (uint4*)scales.data_ptr();
	try {
		host::LaunchKernel(rows ? 2 * cb : cb, 128, words.device())(
				kperm_kernel, w, tiles, (int)wrow, (int)dir, (int)rows, s, blocks, cb);
	} catch (...) {
		(void)cudaGetLastError();
		throw;
	}
}

}  // namespace sglang::muse_spark_fp4
