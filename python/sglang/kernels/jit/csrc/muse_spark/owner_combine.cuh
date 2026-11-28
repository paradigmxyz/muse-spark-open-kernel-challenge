#pragma once
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/mbarrier.cuh>
#include <sgl_kernel/utils.cuh>
namespace sglang {
namespace device::owner_combine {
inline constexpr int kThreads = 256;
inline constexpr int kWarps = kThreads / 32;
template <int kReps> SGL_DEVICE void load_row(const uint4* row, float* x) {
	for (int r = 0; r < kReps; ++r) {
		const uint4 v = row[r * kThreads];
		const uint32_t u[4] = {v.x, v.y, v.z, v.w};
		for (int q = 0; q < 8; ++q)
			x[8 * r + q] = __uint_as_float(q % 2 ? u[q / 2] & 0xffff0000u : u[q / 2] << 16);
	}
}
template <int kTopK, int kHidden, int kWorld, bool kWeightFirst> __global__ void __launch_bounds__(kThreads) owner_combine_kernel( const uint4* routes, const int32_t* route_ranks, const float* scores, const uint4* weight, uint4* out, int rank, float eps) {
	constexpr int kRow = kHidden / 8;
	constexpr int kReps = kRow / kThreads;
	constexpr int kElems = 8 * kReps;
	static_assert(kRow % kThreads == 0 && kTopK <= 32);
	extern __shared__ __align__(128) uint4 rows[];
	__shared__ uint64_t bar;
	__shared__ int order[kTopK];
	__shared__ float order_score[kTopK];
	__shared__ float partials[kWarps][kTopK];
	const int64_t tok = blockIdx.x;
	const int tid = threadIdx.x;
	const int lane = tid % 32;
	float w[kElems];
	load_row<kReps>(weight + tid, w);
	if (tid == 0) {
		ptx::mbar_init(&bar, 1);
		asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
	}
	PDLWaitPrimary<true>();
	PDLTriggerSecondary<true>();
	if (tid == 0) {
		ptx::mbar_arrive_expect_tx(&bar, kTopK * kRow * 16);
		asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"( ptx::to_shared(rows)), "l"(routes + tok * kTopK * kRow), "n"(kTopK * kRow * 16), "r"(ptx::to_shared(&bar)) : "memory");
	}
	if (tid < kTopK) {
		const auto key = [&](int m) { return ((route_ranks[tok * kTopK + m] + kWorld - 1 - rank) % kWorld) * kTopK + m; };
		int pos = 0;
		for (int m = 0; m < kTopK; ++m)
			pos += key(m) < key(tid);
		order[pos] = key(tid);
		order_score[pos] = scores[tok * kTopK + tid];
	}
	__syncthreads();
	int row[kTopK];
	float score[kTopK];
	bool starts_group[kTopK];
	for (int i = 0; i < kTopK; ++i) {
		row[i] = order[i] % kTopK * kRow + tid;
		score[i] = order_score[i];
		starts_group[i] = i > 0 && order[i] / kTopK != order[i - 1] / kTopK;
	}
	ptx::mbar_wait_parity(&bar, 0);
	float part[kTopK];
	for (int i = 0; i < kTopK; ++i) {
		float y[kElems];
		load_row<kReps>(rows + row[i], y);
		for (int e = 0; e < kElems; ++e)
			y[e] = kWeightFirst ? __fmul_rn(y[e], w[e]) : y[e];
		for (int j = 0; j < kElems / 2; ++j)
			y[j] = __fmaf_rn(y[2 * j], y[2 * j], __fmul_rn(y[2 * j + 1], y[2 * j + 1]));
		for (int n = kElems / 2; n > 1; n /= 2)
			for (int j = 0; j < n / 2; ++j)
				y[j] = __fadd_rn(y[2 * j], y[2 * j + 1]);
		part[i] = y[0];
	}
	for (int m = 16; m >= 1; m /= 2)
		for (int i = 0; i < kTopK; ++i)
			part[i] = __fadd_rn(part[i], __shfl_xor_sync(0xffffffffu, part[i], m));
	if (lane == 0) {
		for (int i = 0; i < kTopK; ++i)
			partials[tid / 32][i] = part[i];
	}
	__syncthreads();
	float rstd_lane = 0.0f;
	if (lane < kTopK) {
		float v[kWarps];
		for (int k = 0; k < kWarps; ++k)
			v[k] = partials[k][lane];
		for (int span = kWarps / 2; span >= 1; span /= 2)
			for (int k = 0; k < span; ++k)
				v[k] = __fadd_rn(v[k], v[k + span]);
		asm("{\n\t.reg .f32 q, v;\n\tdiv.full.f32 q, %1, %2;\n\tadd.f32 v, %3, q;\n\trsqrt.approx.ftz.f32 %0, v;\n\t}" : "=f"(rstd_lane) : "f"(v[0]), "f"(static_cast<float>(kHidden)), "f"(eps));
	}
	float acc[kElems] = {};
	uint32_t folded[kElems / 2] = {};
	const auto fold = [&] {
		for (int e = 0; e < kElems / 2; ++e) {
			asm("{\n\t.reg .b32 p;\n\tcvt.rn.bf16x2.f32 p, %2, %1;\n\tadd.rn.bf16x2 %0, %0, p;\n\t}" : "+r"(folded[e]) : "f"(acc[2 * e]), "f"(acc[2 * e + 1]));
			acc[2 * e] = acc[2 * e + 1] = 0.0f;
		}
	};
	for (int i = 0; i < kTopK; ++i) {
		const float rstd = __shfl_sync(0xffffffffu, rstd_lane, i);
		if (starts_group[i]) fold();
		float x[kElems];
		load_row<kReps>(rows + row[i], x);
		for (int e = 0; e < kElems; ++e) {
			const float y = kWeightFirst ? __fmul_rn(__fmul_rn(x[e], w[e]), rstd) : __fmul_rn(__fmul_rn(x[e], rstd), w[e]);
			acc[e] = __fmaf_rn(y, score[i], acc[e]);
		}
	}
	fold();
	for (int r = 0; r < kReps; ++r)
		out[tok * kRow + r * kThreads + tid] = {folded[4 * r], folded[4 * r + 1], folded[4 * r + 2], folded[4 * r + 3]};
}
}
template <int kTopK, int kHidden, int kWorld, bool kWeightFirst> void muse_spark_owner_combine( tvm::ffi::TensorView routes, tvm::ffi::TensorView route_ranks, tvm::ffi::TensorView scores, tvm::ffi::TensorView weight, tvm::ffi::TensorView out, int64_t rank, double eps) {
	using namespace device::owner_combine;
	constexpr auto kernel = owner_combine_kernel<kTopK, kHidden, kWorld, kWeightFirst>;
	constexpr int kSmem = kTopK * kHidden * 2;
	host::RuntimeDeviceCheck(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
	host::LaunchKernel(routes.size(0), kThreads, routes.device(), kSmem)
			.enable_pdl()( kernel, static_cast<const uint4*>(routes.data_ptr()), static_cast<const int32_t*>(route_ranks.data_ptr()), static_cast<const float*>(scores.data_ptr()), static_cast<const uint4*>(weight.data_ptr()), static_cast<uint4*>(out.data_ptr()), static_cast<int>(rank), static_cast<float>(eps));
}
}
