// Muse Spark prefill: per-head QK-norm
#pragma once
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/utils.cuh>
#include <tvm/ffi/container/tensor.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>
namespace sglang {
namespace muse_spark_prefill {
constexpr int kQHeads = 16;
constexpr int kKVHeads = 2;
constexpr int kHeadDim = 64;
constexpr int kTokensPerBlock = 4;
struct QKNormStoreParams {
	const uint4* __restrict__ qkv;
	const int64_t* __restrict__ pos;
	const float* __restrict__ cos_sin;
	const int64_t* __restrict__ loc;
	uint2* __restrict__ q_out;
	uint4* __restrict__ k_out;
	uint2* __restrict__ k_cache;
	uint2* __restrict__ v_cache;
	int64_t qkv_stride16;
	int tokens;
	float eps;
};
SGL_DEVICE float rbf16(float x) {
	return __bfloat162float(__float2bfloat16_rn(x));
}
SGL_DEVICE void unpack8(const uint4& u, float* x) {
	const uint32_t w[4] = {u.x, u.y, u.z, u.w};
	for (int i = 0; i < 4; ++i) {
		x[2 * i] = __uint_as_float(w[i] << 16);
		x[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
	}
}
SGL_DEVICE uint32_t pk_bf16(float a, float b) {
	__nv_bfloat162 v = __floats2bfloat162_rn(a, b);
	return *reinterpret_cast<uint32_t*>(&v);
}
SGL_DEVICE uint2 pk_e4m3x8(const float* y) {
	uint32_t w[2] = {0u, 0u};
	for (int i = 0; i < 8; ++i) {
		const uint32_t b = __nv_cvt_float_to_fp8(y[i], __NV_SATFINITE, __NV_E4M3);
		w[i >> 2] |= b << (8 * (i & 3));
	}
	return make_uint2(w[0], w[1]);
}
template <bool kRope> SGL_DEVICE void norm_rope8(float* x, const float* cs, const float* sn, float eps) {
	float ss = __fadd_rn(__fadd_rn(__fadd_rn(x[0] * x[0], x[1] * x[1]), __fadd_rn(x[2] * x[2], x[3] * x[3])),
											 __fadd_rn(__fadd_rn(x[4] * x[4], x[5] * x[5]), __fadd_rn(x[6] * x[6], x[7] * x[7])));
	for (int o = 4; o > 0; o >>= 1)
		ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, o));
	const float r = rsqrtf(ss / kHeadDim + eps);
	for (int i = 0; i < 8; ++i)
		x[i] = rbf16(x[i] * r);
	if constexpr (kRope) {
		for (int j = 0; j < 4; ++j) {
			const float a = x[2 * j], b = x[2 * j + 1];
			x[2 * j] = rbf16(__fmaf_rn(a, cs[j], -__fmul_rn(b, sn[j])));
			x[2 * j + 1] = rbf16(__fmaf_rn(b, cs[j], __fmul_rn(a, sn[j])));
		}
	}
}
template <bool kRope, bool kUsePDL>
__global__ void __launch_bounds__(128) qk_norm_rope_store_kernel(const QKNormStoreParams __grid_constant__ p) {
	using namespace device;
	PDLWaitPrimary<kUsePDL>();
	PDLTriggerSecondary<kUsePDL>();
	const int t = blockIdx.x * kTokensPerBlock + (threadIdx.x >> 5);
	if (t >= p.tokens) return;
	const int lane = threadIdx.x & 31;
	const int s = lane & 7;
	const uint4* row = p.qkv + t * p.qkv_stride16;
	uint4 xq[4];
	for (int i = 0; i < 4; ++i)
		xq[i] = row[i * 32 + lane];
	const uint4 xkv = row[kQHeads * 8 + lane];
	const int64_t loc = p.loc[t];
	float cs[4] = {1.f, 1.f, 1.f, 1.f}, sn[4] = {0.f, 0.f, 0.f, 0.f};
	if constexpr (kRope) {
		const float4 c = *reinterpret_cast<const float4*>(p.cos_sin + p.pos[t] * kHeadDim + 4 * s);
		const float4 d = *reinterpret_cast<const float4*>(p.cos_sin + p.pos[t] * kHeadDim + kHeadDim / 2 + 4 * s);
		cs[0] = c.x; cs[1] = c.y; cs[2] = c.z; cs[3] = c.w;
		sn[0] = d.x; sn[1] = d.y; sn[2] = d.z; sn[3] = d.w;
	}
	for (int i = 0; i < 4; ++i) {
		float x[8];
		unpack8(xq[i], x);
		norm_rope8<kRope>(x, cs, sn, p.eps);
		p.q_out[static_cast<int64_t>(t) * (kQHeads * 8) + i * 32 + lane] = pk_e4m3x8(x);
	}
	float x[8], raw[8];
	unpack8(xkv, x);
	for (int i = 0; i < 8; ++i)
		raw[i] = x[i];
	norm_rope8<kRope>(x, cs, sn, p.eps);
	if (lane < 16) {
		p.k_out[static_cast<int64_t>(t) * (kKVHeads * 8) + lane] =
				make_uint4(pk_bf16(x[0], x[1]), pk_bf16(x[2], x[3]), pk_bf16(x[4], x[5]), pk_bf16(x[6], x[7]));
		if (loc != 0) p.k_cache[loc * (kKVHeads * 8) + lane] = pk_e4m3x8(x);
	} else if (loc != 0) {
		p.v_cache[loc * (kKVHeads * 8) + (lane - 16)] = pk_e4m3x8(raw);
	}
}
}
template <bool kRope, bool kUsePDL> void muse_spark_prefill_qk_norm_rope_store(tvm::ffi::TensorView qkv,
		tvm::ffi::TensorView positions, tvm::ffi::TensorView cos_sin, tvm::ffi::TensorView cache_loc,
		tvm::ffi::TensorView q_out, tvm::ffi::TensorView k_out, tvm::ffi::TensorView k_cache, tvm::ffi::TensorView v_cache,
		double eps) {
	using namespace host;
	using namespace muse_spark_prefill;
	const int64_t tokens = qkv.size(0);
	RuntimeCheck(qkv.dim() == 2 && qkv.stride(1) == 1 && qkv.stride(0) % 8 == 0, "qkv rows must be 16-byte aligned");
	RuntimeCheck(reinterpret_cast<uintptr_t>(qkv.data_ptr()) % 16 == 0, "qkv base must be 16-byte aligned");
	RuntimeCheck(qkv.size(1) >= (kQHeads + 2 * kKVHeads) * kHeadDim, "qkv too narrow");
	RuntimeCheck(k_cache.size(1) == kKVHeads * kHeadDim && k_cache.stride(0) == k_cache.size(1), "k_cache rows");
	RuntimeCheck(v_cache.size(1) == kKVHeads * kHeadDim && v_cache.stride(0) == v_cache.size(1), "v_cache rows");
	RuntimeCheck(cache_loc.size(0) >= tokens, "cache_loc");
	const auto aligned16 = [](const tvm::ffi::TensorView& t) { return reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0; };
	RuntimeCheck(aligned16(q_out) && aligned16(k_out) && aligned16(k_cache) && aligned16(v_cache), "16-byte aligned outputs");
	if constexpr (kRope) {
		RuntimeCheck(positions.size(0) >= tokens && cos_sin.size(1) == kHeadDim && cos_sin.stride(0) == kHeadDim, "rope");
		RuntimeCheck(aligned16(cos_sin), "16-byte aligned cos_sin");
	}
	if (tokens == 0) return;
	const QKNormStoreParams params{
			.qkv = static_cast<const uint4*>(qkv.data_ptr()), .pos = static_cast<const int64_t*>(positions.data_ptr()),
			.cos_sin = static_cast<const float*>(cos_sin.data_ptr()), .loc = static_cast<const int64_t*>(cache_loc.data_ptr()),
			.q_out = static_cast<uint2*>(q_out.data_ptr()), .k_out = static_cast<uint4*>(k_out.data_ptr()),
			.k_cache = static_cast<uint2*>(k_cache.data_ptr()), .v_cache = static_cast<uint2*>(v_cache.data_ptr()),
			.qkv_stride16 = qkv.stride(0) / 8, .tokens = static_cast<int>(tokens), .eps = static_cast<float>(eps),
	};
	const unsigned blocks = static_cast<unsigned>((tokens + kTokensPerBlock - 1) / kTokensPerBlock);
	LaunchKernel(dim3(blocks), dim3(32 * kTokensPerBlock), qkv.device(), 0)
			.enable_pdl(kUsePDL)(qk_norm_rope_store_kernel<kRope, kUsePDL>, params);
}
}
