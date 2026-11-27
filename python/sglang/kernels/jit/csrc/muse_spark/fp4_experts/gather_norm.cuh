// Pre-expert RMSNorm fused into the expert-major gather of moe.muse_spark_norm_gather_experts, bit-equal to F.rms_norm:
// torch's fused CUDA reduction order (fma over 512 j + 4 t + i, shfl_down 16..1, warps (0 + 2) + (1 + 3), rsqrtf,
// bf16(w * (rstd * x))). One CTA of 128 threads per token of 4096; thread t holds 512 j + 4 t + i (j < 8, i < 4).

#pragma once

#include <sgl_kernel/tensor.h>

#include "../fp4_repack.cuh"
#include <cstdint>

using tvm::ffi::TensorView;

namespace sglang::muse_spark_prefill {
__global__ void __launch_bounds__(128) gather_norm_kernel(const bf16_t* __restrict__ x, const bf16_t* __restrict__ w,
		float eps, const int* __restrict__ ids, int* __restrict__ cursor, const int* __restrict__ starts,
		const int* __restrict__ counts, bf16_t* __restrict__ dest, int* __restrict__ row_of, int* __restrict__ slot_of,
		int shard, int tokens, int k, int topk, int total_rows) {
	__shared__ int s_row[8];
	__shared__ float s_sum[4];
	int t = blockIdx.x;
	if (t >= tokens) return;
	if (threadIdx.x < topk) {
		int s = threadIdx.x;
		int e = ids[(i64)t * topk + s];
		int row = -1;
		if (e >= 0 && e < 32) {
			int pos = atomicAdd(cursor + e, 1);
			if (pos < counts[e]) row = starts[e] + pos;
			if (row >= total_rows) row = -1;
		}
		s_row[s] = row;
		row_of[(i64)t * topk + s] = row;
		if (row >= 0 && slot_of) {
			int d = t / shard;
			slot_of[row] = (d << 24) | ((t - d * shard) * topk + s);
		}
	}
	__syncthreads();
	int rows[8];
	int any = 0;
	for (int s = 0; s < 8; ++s) {
		rows[s] = s < topk ? s_row[s] : -1;
		any |= rows[s] >= 0;
	}
	if (!any) return;
	const uint2* src = (const uint2*)(x + (i64)t * k);
	uint2 v[8];
	for (int i = 0; i < 8; ++i)
		v[i] = src[threadIdx.x + 128 * i];
	float acc = 0.f;
	for (int i = 0; i < 8; ++i) {
		const bf16x2_t* h = (const bf16x2_t*)&v[i];
		float2 a = __bfloat1622float2(h[0]), b = __bfloat1622float2(h[1]);
		acc = __fmaf_rn(a.x, a.x, acc);
		acc = __fmaf_rn(a.y, a.y, acc);
		acc = __fmaf_rn(b.x, b.x, acc);
		acc = __fmaf_rn(b.y, b.y, acc);
	}
	for (int o = 16; o > 0; o >>= 1)
		acc = acc + __shfl_down_sync(0xffffffffu, acc, o);
	if ((threadIdx.x & 31) == 0) s_sum[threadIdx.x >> 5] = acc;
	__syncthreads();
	float var = __fdiv_rn((s_sum[0] + s_sum[2]) + (s_sum[1] + s_sum[3]), (float)k);
	float rstd = rsqrtf(var + eps);
	const uint2* wv = (const uint2*)w;
	for (int i = 0; i < 8; ++i) {
		uint2 graw = __ldg(wv + threadIdx.x + 128 * i);
		const bf16x2_t* g = (const bf16x2_t*)&graw;
		const bf16x2_t* h = (const bf16x2_t*)&v[i];
		bf16x2_t o[2];
		for (int j = 0; j < 2; ++j) {
			float2 gf = __bfloat1622float2(g[j]), xf = __bfloat1622float2(h[j]);
			o[j] = __floats2bfloat162_rn(gf.x * (rstd * xf.x), gf.y * (rstd * xf.y));
		}
		v[i] = *(const uint2*)o;
	}
	for (int s = 0; s < 8; ++s) {
		if (rows[s] < 0) continue;
		u32* d = reinterpret_cast<u32*>(dest + static_cast<i64>(rows[s]) * k);
#pragma unroll
		for (int i = 0; i < 8; ++i) {
			const int c = 4 * (threadIdx.x + 128 * i);
			d[muse_spark_fp4::kperm_pos(c) >> 1] = v[i].x;
			d[muse_spark_fp4::kperm_pos(c + 2) >> 1] = v[i].y;
		}
	}
}

static void gather_norm_launch(View x, View w, double eps, View ids, View cursor, View starts, View counts, View dest,
		View row_of, int* slot_of, int shard) {
	using namespace host;
	RuntimeCheck(x.size(1) == 4096 && x.is_contiguous(), "x [T, 4096]");
	RuntimeCheck(is_type<bf16_t>(w.dtype()) && w.numel() == 4096 && w.is_contiguous(), "w [4096] BF16");
	RuntimeCheck(ids.size(1) <= 8, "topk <= 8");
	int tokens = (int)x.size(0);
	if (tokens == 0) return;
	LaunchKernel(tokens, 128, x.device())(gather_norm_kernel, (const bf16_t*)x.data_ptr(), (const bf16_t*)w.data_ptr(),
			(float)eps, (const int*)ids.data_ptr(), (int*)cursor.data_ptr(), (const int*)starts.data_ptr(),
			(const int*)counts.data_ptr(), (bf16_t*)dest.data_ptr(), (int*)row_of.data_ptr(), slot_of, shard, tokens,
			(int)x.size(1), (int)ids.size(1), (int)dest.size(0));
}

void gather_norm_cuda(
		View x, View w, double eps, View ids, View cursor, View starts, View counts, View dest, View row_of) {
	gather_norm_launch(x, w, eps, ids, cursor, starts, counts, dest, row_of, nullptr, 1);
}

void gather_norm_slots_cuda(View x, View w, double eps, View ids, View cursor, View starts, View counts, View dest,
		View row_of, View slot_of, i64 shard) {
	host::RuntimeCheck(host::is_type<int32_t>(slot_of.dtype()) && slot_of.numel() >= dest.size(0) && shard > 0 &&
												 (x.size(0) - 1) / shard < 8 && shard * ids.size(1) < (1 << 24),
			"slot_of, shard");
	gather_norm_launch(x, w, eps, ids, cursor, starts, counts, dest, row_of, (int*)slot_of.data_ptr(), (int)shard);
}

}  // namespace sglang::muse_spark_prefill
