// Verify QK RMSNorm + RoPE + FP8 Q / K / V-cache store, head_dim 64: bitwise to _qk_rms_norm_fwd_kernel (FP8 KV, RoPE)
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>
#include <tvm/ffi/container/tensor.h>
namespace {
struct QP {
	const uint4* qkv; const void *pos, *loc; const float* cs; uint2* q; uint4* k; uint2 *kc, *vc;
	int ld, T, nh, nq, nkv, p64, l64; float eps;
};
__device__ __forceinline__ int64_t idx(const void* a, bool i64, int t) { return i64 ? ((const int64_t*)a)[t] : ((const int*)a)[t]; }
__device__ __forceinline__ float rb(float x) {
	unsigned short h;
	asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(x));
	return __uint_as_float((uint32_t)h << 16);
}
__device__ __forceinline__ uint2 e4m3x8(const float (&x)[8]) {
	uint32_t w[4];
	for (int i = 0; i < 4; ++i) {
		unsigned short d;
		asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(d) : "f"(x[2 * i + 1]), "f"(x[2 * i]));
		w[i] = d;
	}
	return make_uint2(w[0] | w[1] << 16, w[2] | w[3] << 16);
}
template <int W, int HPB> __global__ void __launch_bounds__(8 * HPB) qkn(const QP p) {
	int s = threadIdx.x & 7, hi = blockIdx.x * HPB + (threadIdx.x >> 3), t = hi / p.nh, h = hi - t * p.nh;
	bool live = t < p.T, kv = h >= p.nq, rot = h < p.nq + p.nkv;
	int64_t loc = 0;
	float c[4] = {1.f, 1.f, 1.f, 1.f}, sn[4] = {0.f, 0.f, 0.f, 0.f};
	if (live && kv) loc = idx(p.loc, p.l64, t);
	if (live && rot) {
		const float4* r = (const float4*)(p.cs + idx(p.pos, p.p64, t) * 64);
		float4 a = r[s], b = r[8 + s];
		c[0] = a.x, c[1] = a.y, c[2] = a.z, c[3] = a.w, sn[0] = b.x, sn[1] = b.y, sn[2] = b.z, sn[3] = b.w;
	}
	asm volatile("griddepcontrol.wait;" ::: "memory");
	asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
	if (!live) return;
	uint4 raw = p.qkv[(int64_t)t * p.ld + h * 8 + s];
	uint32_t r4[4] = {raw.x, raw.y, raw.z, raw.w};
	float x[8];
	for (int i = 0; i < 4; ++i) x[2 * i] = __uint_as_float(r4[i] << 16), x[2 * i + 1] = __uint_as_float(r4[i] & 0xffff0000u);
	float q[8];
	for (int i = 0; i < 8; ++i) q[i] = x[i] * x[i];
	for (int w = 1; w < W; w *= 2)
		for (int i = 0; i < 8; i += 2 * w) q[i] = __fadd_rn(q[i], q[i + w]);
	for (int o = 4; o; o >>= 1)
		for (int i = 0; i < 8; i += W) q[i] = __fadd_rn(q[i], __shfl_xor_sync(~0u, q[i], o));
	for (int w = 4; w >= W; w /= 2)
		for (int i = 0; i < w; i += W) q[i] = __fadd_rn(q[i], q[i + w]);
	if (rot) {
		float r = rsqrtf(q[0] * (1.0f / 64) + p.eps);
		for (int i = 0; i < 8; ++i) x[i] = rb(x[i] * r);
		for (int j = 0; j < 4; ++j) {
			float a = x[2 * j], b = x[2 * j + 1];
			x[2 * j] = rb(__fmaf_rn(a, c[j], -__fmul_rn(b, sn[j]))), x[2 * j + 1] = rb(__fmaf_rn(b, c[j], __fmul_rn(a, sn[j])));
		}
	}
	if (!kv) {
		p.q[(t * p.nq + h) * 8 + s] = e4m3x8(x);
		return;
	}
	int kh = (h - p.nq) % p.nkv;
	if (rot) {
		uint32_t b[4];
		for (int i = 0; i < 4; ++i) asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(b[i]) : "f"(x[2 * i + 1]), "f"(x[2 * i]));
		p.k[(t * p.nkv + kh) * 8 + s] = make_uint4(b[0], b[1], b[2], b[3]);
	}
	if (loc) (rot ? p.kc : p.vc)[(loc * p.nkv + kh) * 8 + s] = e4m3x8(x);
}
}
namespace sglang {
struct MuseSparkQKNormStoreVerify {
	using TV = const tvm::ffi::TensorView;
	static void run(TV qkv, TV pos, TV cs, TV loc, TV q, TV k, TV kc, TV vc, double eps, int64_t mode) {
		using namespace host;
		int T = qkv.size(0), nq = q.size(1) / 64, nkv = k.size(1) / 64, nh = nq + 2 * nkv, heads = T * nh;
		QP p{(const uint4*)qkv.data_ptr(), pos.data_ptr(), loc.data_ptr(), (const float*)cs.data_ptr(),
				 (uint2*)q.data_ptr(), (uint4*)k.data_ptr(), (uint2*)kc.data_ptr(), (uint2*)vc.data_ptr(), (int)(qkv.stride(0) / 8), T, nh, nq,
				 nkv, pos.dtype().bits == 64, loc.dtype().bits == 64, (float)eps};
		cudaStream_t st = LaunchKernel::resolve_device(qkv.device());
		auto go = [&]<int W, int HPB>() { LaunchKernel(dim3((heads + HPB - 1) / HPB), dim3(8 * HPB), st).enable_pdl(true)(qkn<W, HPB>, p); };
		if (heads <= 1056)
			mode == 1 ? go.template operator()<2, 8>() : mode == 2 ? go.template operator()<4, 8>() : go.template operator()<8, 8>();
		else if (heads <= 2640 || mode == 1)
			mode == 1 ? go.template operator()<2, 20>() : mode == 2 ? go.template operator()<4, 20>() : go.template operator()<8, 20>();
		else
			mode == 2 ? go.template operator()<4, 32>() : go.template operator()<8, 32>();
	}
};
}
