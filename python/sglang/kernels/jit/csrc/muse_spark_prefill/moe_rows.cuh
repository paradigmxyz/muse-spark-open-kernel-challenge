#pragma once
#include <sgl_kernel/utils.cuh>
#include <tvm/ffi/container/tensor.h>
namespace sglang {
using B2 = __nv_bfloat162;
using TV = tvm::ffi::TensorView;
template <class V>
__device__ void unpack(const V& v, float* f) {
	for (int i = 0; i < sizeof(V) / 4; ++i) f[2 * i] = __low2float(((const B2*)&v)[i]), f[2 * i + 1] = __high2float(((const B2*)&v)[i]);
}
template <class V>
__device__ V pack(const float* f) {
	V v;
	for (int i = 0; i < sizeof(V) / 4; ++i) ((B2*)&v)[i] = __floats2bfloat162_rn(f[2 * i], f[2 * i + 1]);
	return v;
}
__global__ void __launch_bounds__(128) norm_k(const void* __restrict__ xp, const void* __restrict__ wp, void* __restrict__ yp, float eps) {
	__shared__ float red[4];
	const int t = threadIdx.x;
	const uint2* x = (const uint2*)xp + blockIdx.x * 1024 + t;
	float f[32], g[4], s = 0;
	for (int j = 0; j < 8; ++j) unpack(x[j * 128], f + 4 * j);
	for (int j = 0; j < 32; ++j) s = s + f[j] * f[j];
	for (int off = 16; off; off >>= 1) s = s + __shfl_down_sync(~0u, s, off);
	if (t % 32 == 0) red[t / 32] = s;
	__syncthreads();
	const float r = rsqrtf((red[0] + red[2] + (red[1] + red[3])) / 4096 + eps);
	for (int j = 0; j < 8; ++j) {
		unpack(((const uint2*)wp)[j * 128 + t], g);
		for (int e = 0; e < 4; ++e) g[e] = g[e] * (r * f[4 * j + e]);
		((uint2*)yp)[blockIdx.x * 1024 + j * 128 + t] = pack<uint2>(g);
	}
}
__global__ void __launch_bounds__(256, 3)
  finalize_k(const void* __restrict__ xp, const float* __restrict__ s, const void* __restrict__ wp, void* __restrict__ yp, float eps) {
	__shared__ float red[8][8];
	const int t = threadIdx.x, lane = t % 32, tok = blockIdx.x;
	const uint4* x = (const uint4*)xp + tok * 4096 + t;
	float w[16], part[8], acc[16] = {};
	unpack(((const uint4*)wp)[t], w);
	unpack(((const uint4*)wp)[256 + t], w + 8);
#pragma unroll
	for (int k0 = 0; k0 < 8; k0 += 4) {
		uint4 raw[8];
#pragma unroll
		for (int k = 0; k < 8; ++k) raw[k] = x[(k0 + k / 2) * 512 + k % 2 * 256];
#pragma unroll
		for (int k = 0; k < 4; ++k) {
			float y[16];
			unpack(raw[2 * k], y);
			unpack(raw[2 * k + 1], y + 8);
#pragma unroll
			for (int j = 0; j < 16; ++j) y[j] = __fmul_rn(w[j], y[j]);
#pragma unroll
			for (int i = 0; i < 8; ++i) y[i] = __fmaf_rn(y[2 * i], y[2 * i], __fmul_rn(y[2 * i + 1], y[2 * i + 1]));
#pragma unroll
			for (int h = 1; h < 8; h *= 2)
				for (int i = 0; i < 8; i += 2 * h) y[i] = __fadd_rn(y[i], y[i + h]);
			part[k0 + k] = y[0];
		}
	}
#pragma unroll
	for (int k = 0; k < 8; ++k) {
		for (int off = 16; off; off >>= 1) part[k] = __fadd_rn(part[k], __shfl_xor_sync(~0u, part[k], off));
		if (!lane) red[k][t / 32] = part[k];
	}
	__syncthreads();
#pragma unroll
	for (int k = 0; k < 8; ++k) {
		float v = red[k][lane % 8], q, y[16];
		for (int off = 4; off; off >>= 1) v = __fadd_rn(v, __shfl_xor_sync(~0u, v, off));
		asm("div.full.f32 %0, %1, 0f45800000;" : "=f"(q) : "f"(v));
		asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(q) : "f"(__fadd_rn(eps, q)));
		unpack(__ldcs(x + k * 512), y);
		unpack(__ldcs(x + k * 512 + 256), y + 8);
#pragma unroll
		for (int j = 0; j < 16; ++j) acc[j] = __fmaf_rn(__fmul_rn(__fmul_rn(w[j], y[j]), q), s[tok * 8 + k], acc[j]);
	}
	((uint4*)yp)[tok * 512 + t] = pack<uint4>(acc);
	((uint4*)yp)[tok * 512 + 256 + t] = pack<uint4>(acc + 8);
}
void moe_norm(TV x, TV w, TV y, double eps) { host::LaunchKernel(x.size(0), 128, x.device())(norm_k, x.data_ptr(), w.data_ptr(), y.data_ptr(), eps); }
void moe_finalize(TV x, TV s, TV w, TV y, double eps) {
	host::LaunchKernel(x.size(0), 256, x.device())(finalize_k, x.data_ptr(), (float*)s.data_ptr(), w.data_ptr(), y.data_ptr(), eps);
}
}  // namespace sglang
