#include <sgl_kernel/vec.cuh>
#include <tvm/ffi/container/tensor.h>
namespace sglang::muse_qk_norm_kv_store {
using tvm::ffi::TensorView;
struct Params {
	const bf16_t* qkv;
	const int64_t* pos;
	const float* cos_sin;
	const int64_t* loc;
	const int64_t* slot_map;
	fp8_e4m3_t* q_out;
	fp8_e4m3_t* k_cache;
	fp8_e4m3_t* v_cache;
	int64_t qkv_stride, cache_stride;
	uint32_t num_tokens;
	float eps;
};
SGL_DEVICE float bf16_round(float x) {
	return __bfloat162float(__float2bfloat16_rn(x));
}
SGL_DEVICE float group_sum(float v) {
	for (int offset = 4; offset > 0; offset /= 2) v = __fadd_rn(v, __shfl_xor_sync(~0u, v, offset));
	return v;
}
template <int kQ, int kKV, int kCols, bool kRope, bool kPDL> __global__ void kernel(const __grid_constant__ Params p) {
	constexpr int kRows = kQ + 2 * kKV, kPasses = (kRows + 3) / 4;
	const uint32_t t = blockIdx.x * 4 + threadIdx.x / 32, g = threadIdx.x % 32 / 8, col = threadIdx.x % 8 * 8;
	if (t >= p.num_tokens) return;
	device::PDLWaitPrimary<kPDL>();
	device::AlignedVector<bf16_t, 8> raw[kPasses];
	for (int s = 0; s < kPasses; ++s) {
		if (s * 4 + g < kRows) raw[s].load(p.qkv + t * p.qkv_stride + (s * 4 + g) * 64 + col);
	}
	const int64_t loc = p.loc[t];
	const int64_t slot = p.slot_map != nullptr && loc != 0 ? p.slot_map[loc] : loc;
	device::AlignedVector<float, 4> cs, sn;
	if constexpr (kRope) {
		cs.load(p.cos_sin + p.pos[t] * 64 + col / 2);
		sn.load(p.cos_sin + p.pos[t] * 64 + 32 + col / 2);
	}
	device::PDLTriggerSecondary<kPDL>();
	for (int s = 0; s < kPasses; ++s) {
		const int r = s * 4 + g;
		float x[8], sq[4], sum, var, rstd;
		for (int i = 0; i < 8; ++i) x[i] = r < kRows ? static_cast<float>(raw[s][i]) : 0.0f;
		for (int i = 0; i < 4; ++i) sq[i] = __fmaf_rn(x[2 * i], x[2 * i], __fmul_rn(x[2 * i + 1], x[2 * i + 1]));
		if constexpr (kCols == 8) {
			sum = group_sum(__fadd_rn(__fadd_rn(sq[0], sq[1]), __fadd_rn(sq[2], sq[3])));
		} else if constexpr (kCols == 4) {
			sum = __fadd_rn(group_sum(__fadd_rn(sq[0], sq[1])), group_sum(__fadd_rn(sq[2], sq[3])));
		} else {
			sum = __fadd_rn(__fadd_rn(group_sum(sq[0]), group_sum(sq[2])), __fadd_rn(group_sum(sq[1]), group_sum(sq[3])));
		}
		asm("div.full.f32 %0, %1, %2;" : "=f"(var) : "f"(sum), "f"(64.0f));
		asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(rstd) : "f"(__fadd_rn(var, p.eps)));
		if (r >= kRows) continue;
		const bool is_v = r >= kQ + kKV;
		for (int i = 0; i < 8; ++i) x[i] = is_v ? x[i] : bf16_round(__fmul_rn(x[i], rstd));
		for (int i = 0; kRope && !is_v && i < 8; i += 2) {
			const float a = x[i], b = x[i + 1];
			x[i] = bf16_round(__fmaf_rn(a, cs[i / 2], -__fmul_rn(b, sn[i / 2])));
			x[i + 1] = bf16_round(__fmaf_rn(b, cs[i / 2], __fmul_rn(a, sn[i / 2])));
		}
		device::AlignedVector<uint16_t, 4> out;
		for (int i = 0; i < 4; ++i) {
			out[i] = __nv_cvt_float2_to_fp8x2(make_float2(x[2 * i], x[2 * i + 1]), __NV_SATFINITE, __NV_E4M3);
		}
		if (r < kQ) {
			out.store(p.q_out + (int64_t{t} * kQ + r) * 64 + col);
		} else if (loc != 0) {
			out.store((is_v ? p.v_cache : p.k_cache) + slot * p.cache_stride + (r - kQ - (is_v ? kKV : 0)) * 64 + col);
		}
	}
}
template <int kQ, int kKV, bool kRope, bool kPDL> void run( TensorView qkv, TensorView pos, TensorView cos_sin, TensorView loc, tvm::ffi::Optional<TensorView> slot_map, TensorView q_out, TensorView k_cache, TensorView v_cache, double eps, int64_t cols) {
	const auto kern = cols == 2 ? &kernel<kQ, kKV, 2, kRope, kPDL> : (cols == 4 ? &kernel<kQ, kKV, 4, kRope, kPDL> : &kernel<kQ, kKV, 8, kRope, kPDL>);
	const Params p{
			static_cast<const bf16_t*>(qkv.data_ptr()), static_cast<const int64_t*>(pos.data_ptr()), static_cast<const float*>(cos_sin.data_ptr()), static_cast<const int64_t*>(loc.data_ptr()), slot_map.has_value() ? static_cast<const int64_t*>(slot_map.value().data_ptr()) : nullptr,
			static_cast<fp8_e4m3_t*>(q_out.data_ptr()), static_cast<fp8_e4m3_t*>(k_cache.data_ptr()), static_cast<fp8_e4m3_t*>(v_cache.data_ptr()), qkv.stride(0), k_cache.stride(0), static_cast<uint32_t>(qkv.size(0)), static_cast<float>(eps)};
	host::LaunchKernel((p.num_tokens + 3) / 4, 128, qkv.device()).enable_pdl(kPDL)(kern, p);
}
}
