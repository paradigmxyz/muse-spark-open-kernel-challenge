// QK RMS norm, interleaved RoPE, E4M3 query cast and FP8 K/V store in one launch, bitwise to stock's chain
// (Triton QK norm order, torch E4M3 casts).

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cassert>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

using tvm::ffi::TensorView;

namespace qk_norm_rope_fp8 {

struct Params {
	const uint4* qkv;
	const int64_t* pos;
	const float* cos_sin;
	const int64_t* loc;
	uint2* q8;
	uint2* kc;
	uint2* vc;
	int64_t stride16;
	int64_t rows;
	float eps;
	int tokens;
	int nanmode;
	int lanes;
};

SGL_DEVICE float div_full(float a, float b) {
	float r;
	asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
	return r;
}

SGL_DEVICE float rsqrt_ftz(float a) {
	float r;
	asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(a));
	return r;
}

SGL_DEVICE float bf16r(float x) {
	return __bfloat162float(__float2bfloat16_rn(x));
}

SGL_DEVICE uint32_t e4m3x2(float lo, float hi) {
	return (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(lo, hi), __NV_SATFINITE, __NV_E4M3);
}

SGL_DEVICE uint32_t nan_fix(uint32_t b, float x, int shift, int mode) {
	if (mode != 0 && x != x)
		b = (b & ~(0xFFu << shift)) | ((0x7Fu | (mode == 1 ? (__float_as_uint(x) >> 24) & 0x80u : 0u)) << shift);
	return b;
}

SGL_DEVICE uint2 e4m3x8(const float* v, int mode) {
	uint32_t b0 = e4m3x2(v[0], v[1]) | (e4m3x2(v[2], v[3]) << 16);
	uint32_t b1 = e4m3x2(v[4], v[5]) | (e4m3x2(v[6], v[7]) << 16);
	if (mode != 0) {
#pragma unroll
		for (int j = 0; j < 4; ++j) {
			b0 = nan_fix(b0, v[j], 8 * j, mode);
			b1 = nan_fix(b1, v[4 + j], 8 * j, mode);
		}
	}
	return make_uint2(b0, b1);
}

SGL_DEVICE void unpack(const uint4& r, float* x) {
	uint32_t w[4] = {r.x, r.y, r.z, r.w};
#pragma unroll
	for (int j = 0; j < 4; ++j) {
		x[2 * j] = __uint_as_float(w[j] << 16);
		x[2 * j + 1] = __uint_as_float(w[j] & 0xFFFF0000u);
	}
}

// A 64-wide row's sum of squares in the Triton QK norm's order: thread fma, butterfly over 32 / 16 / 8 lanes.
SGL_DEVICE float sum_squares(const float* x, int lanes) {
	float f[4];
#pragma unroll
	for (int j = 0; j < 4; ++j)
		f[j] = __fmaf_rn(x[2 * j], x[2 * j], __fmul_rn(x[2 * j + 1], x[2 * j + 1]));
	if (lanes == 8) {
		float s = __fadd_rn(__fadd_rn(f[0], f[1]), __fadd_rn(f[2], f[3]));
#pragma unroll
		for (int o = 4; o > 0; o >>= 1)
			s = __fadd_rn(s, __shfl_xor_sync(0xFFFFFFFFu, s, o));
		return s;
	}
	if (lanes == 16) {
		float a = __fadd_rn(f[0], f[1]), b = __fadd_rn(f[2], f[3]);
#pragma unroll
		for (int o = 4; o > 0; o >>= 1) {
			a = __fadd_rn(a, __shfl_xor_sync(0xFFFFFFFFu, a, o));
			b = __fadd_rn(b, __shfl_xor_sync(0xFFFFFFFFu, b, o));
		}
		return __fadd_rn(a, b);
	}
#pragma unroll
	for (int o = 4; o > 0; o >>= 1)
#pragma unroll
		for (int j = 0; j < 4; ++j)
			f[j] = __fadd_rn(f[j], __shfl_xor_sync(0xFFFFFFFFu, f[j], o));
	return __fadd_rn(__fadd_rn(f[0], f[2]), __fadd_rn(f[1], f[3]));
}

// A token: 20 head rows of 64 (16 q, 2 k, 2 v), 8 threads a row, 160 a token (no warp spans two).
// K/V rows for pool slot 0 (padding) are skipped, as in store_cache.
template <bool ROPE>
__global__ void __launch_bounds__(256) qk_norm_rope_fp8_store_kernel(Params p) {
	int gt = blockIdx.x * 256 + threadIdx.x;
	int row = gt >> 3, t = gt & 7;
	int tok = row / 20, h = row - tok * 20;
	if (tok >= p.tokens) return;
	asm volatile("griddepcontrol.wait;" ::: "memory");
	uint4 raw = p.qkv[(int64_t)tok * p.stride16 + h * 8 + t];
	int64_t lc = h >= 16 ? p.loc[tok] : 0;
	float4 cs, sn;
	if (ROPE && h < 18) {
		const float4* row_cs = (const float4*)(p.cos_sin + p.pos[tok] * 64);
		cs = row_cs[t];
		sn = row_cs[8 + t];
	}
	float x[8];
	unpack(raw, x);
	float s = sum_squares(x, p.lanes);
	uint2 out;
	if (h < 18) {
		float rstd = rsqrt_ftz(__fadd_rn(p.eps, div_full(s, 64.f)));
		float n[8];
#pragma unroll
		for (int j = 0; j < 8; ++j)
			n[j] = bf16r(__fmul_rn(rstd, x[j]));
		if (ROPE) {
			float c[4] = {cs.x, cs.y, cs.z, cs.w};
			float sv[4] = {sn.x, sn.y, sn.z, sn.w};
			float o[8];
#pragma unroll
			for (int j = 0; j < 4; ++j) {
				o[2 * j] = bf16r(__fmaf_rn(n[2 * j], c[j], -__fmul_rn(n[2 * j + 1], sv[j])));
				o[2 * j + 1] = bf16r(__fmaf_rn(n[2 * j + 1], c[j], __fmul_rn(n[2 * j], sv[j])));
			}
#pragma unroll
			for (int j = 0; j < 8; ++j)
				n[j] = o[j];
		}
		out = e4m3x8(n, p.nanmode);
	} else {
		out = e4m3x8(x, p.nanmode);
	}
	if (h < 16) {
		p.q8[((int64_t)tok * 16 + h) * 8 + t] = out;
	} else if (lc != 0) {
		// As in store_cache: a slot id outside the cache is a device assert, never a stray write.
		assert(lc > 0 && lc < p.rows);
		int64_t r = lc * 16 + (h & 1) * 8 + t;
		if (h < 18)
			p.kc[r] = out;
		else
			p.vc[r] = out;
	}
}

}  // namespace qk_norm_rope_fp8

namespace sglang {

struct QKNormRopeFP8Store {
	static bool one_byte(const TensorView& t) {
		return t.dtype().bits == 8 && t.dtype().lanes == 1;
	}
	static bool cache_ok(const TensorView& c) {
		return c.dim() == 2 && c.size(1) == 128 && c.is_contiguous() && one_byte(c);
	}

	static void run(TensorView qkv, TensorView pos, TensorView cos_sin, TensorView loc, TensorView q8, TensorView kc,
			TensorView vc, double eps, bool rope, int64_t nanmode, int64_t lanes) {
		using namespace host;
		RuntimeCheck(qkv.dim() == 2 && is_type<bf16_t>(qkv.dtype()) && qkv.stride(1) == 1 && qkv.size(1) >= 1280 &&
										 qkv.stride(0) % 8 == 0 && ((uintptr_t)qkv.data_ptr() & 15) == 0 &&
										 qkv.device().device_type == kDLCUDA,
				"qkv");
		int T = (int)qkv.size(0);
		RuntimeCheck(q8.is_contiguous() && one_byte(q8) && q8.numel() == (int64_t)T * 1024, "q8");
		RuntimeCheck(cache_ok(kc) && cache_ok(vc), "cache");
		RuntimeCheck(is_type<int64_t>(loc.dtype()) && loc.is_contiguous() && loc.numel() >= T, "cache_loc");
		if (rope) {
			RuntimeCheck(is_type<int64_t>(pos.dtype()) && pos.is_contiguous() && pos.numel() >= T &&
											 is_type<fp32_t>(cos_sin.dtype()) && cos_sin.dim() == 2 && cos_sin.size(1) == 64 &&
											 cos_sin.is_contiguous(),
					"rope tables");
		}
		RuntimeCheck(nanmode >= 0 && nanmode <= 2, "nanmode");
		RuntimeCheck(lanes == 8 || lanes == 16 || lanes == 32, "lanes");
		if (T == 0) return;
		qk_norm_rope_fp8::Params p;
		p.qkv = (const uint4*)qkv.data_ptr();
		p.pos = rope ? (const int64_t*)pos.data_ptr() : nullptr;
		p.cos_sin = rope ? (const float*)cos_sin.data_ptr() : nullptr;
		p.loc = (const int64_t*)loc.data_ptr();
		p.q8 = (uint2*)q8.data_ptr();
		p.kc = (uint2*)kc.data_ptr();
		p.vc = (uint2*)vc.data_ptr();
		p.stride16 = qkv.stride(0) / 8;
		p.rows = kc.size(0) < vc.size(0) ? kc.size(0) : vc.size(0);
		p.eps = (float)eps;
		p.tokens = T;
		p.nanmode = (int)nanmode;
		p.lanes = (int)lanes;
		LaunchKernel launch(dim3((unsigned)(((int64_t)T * 160 + 255) / 256)), 256, qkv.device());
		launch.enable_pdl(true);
		launch(rope ? qk_norm_rope_fp8::qk_norm_rope_fp8_store_kernel<true>
								: qk_norm_rope_fp8::qk_norm_rope_fp8_store_kernel<false>,
				p);
	}
};

}  // namespace sglang
