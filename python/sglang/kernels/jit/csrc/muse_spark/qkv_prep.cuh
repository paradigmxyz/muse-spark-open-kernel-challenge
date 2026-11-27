// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Patrick Steele <p@psteele.net>, <patrick@hyperprior.net>
// Licensed under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0).

#pragma once
#include <sgl_kernel/utils.cuh>

#include "host_helpers.cuh"
#include <cassert>
namespace sglang {
struct QKVPrepParams {
	const __nv_bfloat16 *x, *v;
	void* q;
	__nv_bfloat16* k;
	const int64_t* pos;
	const float* cs;
	const void* loc;
	uint8_t *kc, *vc;
	int64_t stride, vstride, kcstride, vcstride, capacity;
	int tokens, write_tokens, qheads, kvheads;
	float eps;
};
__device__ __forceinline__ float bf16_round(float x) {
	return __bfloat162float(__float2bfloat16_rn(x));
}
__device__ __forceinline__ uint8_t to_e4m3(float x) {
	return __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
}
template <int Pairs>
__device__ __forceinline__ void load_pairs(const __nv_bfloat16* src, float* a, float* b) {
	if constexpr (Pairs == 8) {
		load_pairs<4>(src, a, b);
		load_pairs<4>(src + 8, a + 4, b + 4);
		return;
	} else {
		union Values {
			uint4 wide;
			uint2 half;
			__nv_bfloat162 pair[4];
		} values;
		if constexpr (Pairs == 4) {
			if (reinterpret_cast<uintptr_t>(src) % 16 == 0)
				values.wide = *reinterpret_cast<const uint4*>(src);
			else {
#pragma unroll
				for (int i = 0; i < Pairs; ++i)
					values.pair[i] = reinterpret_cast<const __nv_bfloat162*>(src)[i];
			}
		} else if constexpr (Pairs == 2) {
			if (reinterpret_cast<uintptr_t>(src) % 8 == 0)
				values.half = *reinterpret_cast<const uint2*>(src);
			else {
#pragma unroll
				for (int i = 0; i < Pairs; ++i)
					values.pair[i] = reinterpret_cast<const __nv_bfloat162*>(src)[i];
			}
		}
#pragma unroll
		for (int i = 0; i < Pairs; ++i) {
			const float2 v = __bfloat1622float2(values.pair[i]);
			a[i] = v.x;
			b[i] = v.y;
		}
	}
}
template <int Pairs>
__device__ __forceinline__ void store_fp8_pairs(uint8_t* dst, uint64_t packed) {
	if constexpr (Pairs == 4) {
		if (reinterpret_cast<uintptr_t>(dst) % 8 == 0) {
			*reinterpret_cast<uint64_t*>(dst) = packed;
			return;
		}
	} else if constexpr (Pairs == 2) {
		if (reinterpret_cast<uintptr_t>(dst) % 4 == 0) {
			*reinterpret_cast<uint32_t*>(dst) = static_cast<uint32_t>(packed);
			return;
		}
	}
#pragma unroll
	for (int i = 0; i < Pairs; ++i)
		reinterpret_cast<uint16_t*>(dst)[i] = static_cast<uint16_t>(packed >> (16 * i));
}
template <int Pairs>
__device__ __forceinline__ void quantize_pairs(uint8_t* dst, const float* even, const float* odd) {
	uint64_t packed[(Pairs + 3) / 4] = {};
#pragma unroll
	for (int pair = 0; pair < Pairs; ++pair) {
		const uint16_t low = to_e4m3(even[pair]);
		const uint16_t high = to_e4m3(odd[pair]);
		packed[pair / 4] |= static_cast<uint64_t>(low | (high << 8)) << (16 * (pair % 4));
	}
#pragma unroll
	for (int word = 0; word < (Pairs + 3) / 4; ++word)
		store_fp8_pairs<(Pairs < 4 ? Pairs : 4)>(dst + word * 8, packed[word]);
}
template <bool Rope, bool Prep, typename Index, int Pairs>
__global__ void qkv_prep_kernel(QKVPrepParams p) {
	constexpr int Lanes = 32 / Pairs, Rows = 128 / Lanes;
	const int lane = threadIdx.x % Lanes, row = blockIdx.x * Rows + threadIdx.x / Lanes;
	const int heads = Prep ? p.qheads + 2 * p.kvheads : 2 * p.kvheads;
	const int token = row / heads, head = row % heads;
	if (token >= p.tokens) return;
	const bool is_q = Prep && head < p.qheads;
	const bool is_v = head >= (Prep ? p.qheads + p.kvheads : p.kvheads);
	const int kh = head - (Prep ? p.qheads : 0) - (is_v ? p.kvheads : 0);
	const __nv_bfloat16* src;
	if constexpr (Prep)
		src = p.x + token * p.stride + head * 64;
	else
		src = is_v ? p.v + token * p.vstride + kh * 64 : p.x + token * p.stride + kh * 64;
	float a[Pairs], b[Pairs];
	load_pairs<Pairs>(src + lane * Pairs * 2, a, b);
	if constexpr (Prep) {
		if (!is_v) {
			float sums[Pairs];
#pragma unroll
			for (int i = 0; i < Pairs; ++i)
				sums[i] = fmaf(a[i], a[i], __fmul_rn(b[i], b[i]));
#pragma unroll
			for (int step = 1; step < Pairs; step *= 2) {
#pragma unroll
				for (int i = 0; i < Pairs; i += 2 * step)
					sums[i] = __fadd_rn(sums[i], sums[i + step]);
			}
			float sum = sums[0];
			const unsigned mask = __activemask();
#pragma unroll
			for (int offset = Lanes / 2; offset; offset /= 2)
				sum = __fadd_rn(sum, __shfl_xor_sync(mask, sum, offset));
			const float variance = __fadd_rn(__fmul_rn(sum, 1.0f / 64), p.eps);
			float r;
			asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(variance));
#pragma unroll
			for (int i = 0; i < Pairs; ++i) {
				a[i] = bf16_round(a[i] * r);
				b[i] = bf16_round(b[i] * r);
				if constexpr (Rope) {
					const float* cs = p.cs + p.pos[token] * 64;
					const int freq = lane * Pairs + i;
					const float c = cs[freq], s = cs[32 + freq];
					const float even = fmaf(a[i], c, -__fmul_rn(b[i], s));
					b[i] = bf16_round(fmaf(b[i], c, __fmul_rn(a[i], s)));
					a[i] = bf16_round(even);
				}
			}
			if (is_q) {
				uint8_t* dst = static_cast<uint8_t*>(p.q) + (token * p.qheads + head) * 64;
				quantize_pairs<Pairs>(dst + lane * Pairs * 2, a, b);
			} else {
				__nv_bfloat16* dst = p.k + (token * p.kvheads + kh) * 64;
#pragma unroll
				for (int i = 0; i < Pairs; ++i)
					reinterpret_cast<__nv_bfloat162*>(dst)[lane * Pairs + i] = __floats2bfloat162_rn(a[i], b[i]);
			}
		}
	}
	if (!is_q && token < p.write_tokens) {
		const int64_t loc = static_cast<const Index*>(p.loc)[token];
		assert(loc >= 0 && loc < p.capacity);
		if (loc != 0) {
			uint8_t* dst = (is_v ? p.vc + loc * p.vcstride : p.kc + loc * p.kcstride) + kh * 64;
			quantize_pairs<Pairs>(dst + lane * Pairs * 2, a, b);
		}
	}
}
struct QKVPrep {
	using TensorView = muse_host::TensorView;
	using OptionalTensor = muse_host::OptionalTensor;
	static void
	run(TensorView x,
			TensorView q,
			TensorView k,
			TensorView v,
			OptionalTensor pos,
			OptionalTensor cs,
			TensorView kc,
			TensorView vc,
			TensorView loc,
			int64_t qheads,
			int64_t kvheads,
			double eps,
			bool prep) {
		using namespace host;
		using namespace muse_host;
		auto device = SymbolicDevice{};
		auto T = SymbolicSize{"tokens"};
		auto C = SymbolicSize{"capacity"};
		check_tensor<bf16_t>(x, device, {T, -1}, {-1, 1});
		for (auto cache : {kc, vc})
			check_tensor<fp8_e4m3_t>(cache, device, {C, kvheads, 64}, {-1, 64, 1});
		check_tensor<int32_t, int64_t>(loc, device, {-1}, {1});
		if (prep) {
			RuntimeCheck(x.size(1) >= (qheads + 2 * kvheads) * 64);
			check_tensor<fp8_e4m3_t>(q, device, {T, qheads * 64}, {qheads * 64, 1});
			check_tensor<bf16_t>(k, device, {T, kvheads * 64}, {kvheads * 64, 1});
		} else {
			RuntimeCheck(x.size(1) == kvheads * 64);
			check_tensor<bf16_t>(v, device, {T, kvheads * 64}, {-1, 1});
		}
		const bool rope = pos.has_value();
		if (rope) {
			check_tensor<int64_t>(pos.value(), device, {T}, {1});
			check_tensor<float>(cs.value(), device, {-1, 64}, {64, 1});
		}
		const int tokens = x.size(0);
		QKVPrepParams p{
				.x = tensor_data<const __nv_bfloat16>(x),
				.v = tensor_data<const __nv_bfloat16>(v),
				.q = q.data_ptr(),
				.k = tensor_data<__nv_bfloat16>(k),
				.pos = rope ? tensor_data<const int64_t>(pos.value()) : nullptr,
				.cs = rope ? tensor_data<const float>(cs.value()) : nullptr,
				.loc = loc.data_ptr(),
				.kc = tensor_data<uint8_t>(kc),
				.vc = tensor_data<uint8_t>(vc),
				.stride = x.stride(0),
				.vstride = v.stride(0),
				.kcstride = kc.stride(0),
				.vcstride = vc.stride(0),
				.capacity = kc.size(0),
				.tokens = tokens,
				.write_tokens = int(std::min<int64_t>(tokens, loc.size(0))),
				.qheads = int(qheads),
				.kvheads = int(kvheads),
				.eps = float(eps)};
		if (!tokens) return;
		const int heads = prep ? qheads + 2 * kvheads : 2 * kvheads;
		auto launch = [&]<bool Rope, bool Prep, typename Index>() {
			auto vectorized = [&]<int Pairs>() {
				constexpr int rows = 4 * Pairs;
				LaunchKernel((tokens * heads + rows - 1) / rows, 128, device.unwrap())(
						qkv_prep_kernel<Rope, Prep, Index, Pairs>, p);
			};
			const int norm_rows = tokens * heads;
			if (Prep && norm_rows >= 65536)
				vectorized.template operator()<8>();
			else if (!Prep || norm_rows >= 8192)
				vectorized.template operator()<4>();
			else
				vectorized.template operator()<2>();
		};
		auto indexed = [&]<typename Index>() {
			if (!prep)
				launch.template operator()<false, false, Index>();
			else if (rope)
				launch.template operator()<true, true, Index>();
			else
				launch.template operator()<false, true, Index>();
		};
		if (loc.dtype().bits == 32)
			indexed.template operator()<int32_t>();
		else
			indexed.template operator()<int64_t>();
	}
};
}
