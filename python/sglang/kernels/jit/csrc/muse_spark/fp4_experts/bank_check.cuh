#pragma once

#include "common.cuh"

namespace sglang::small_m_experts {

using namespace sglang::muse_spark_fp4_experts;

SGL_DEVICE void dec4_marlin(u32 w, u32 sp, u32* a) {
	a[0] = hmul2<0>(fp4x2(w << 12), sp);
	a[1] = hmul2<1>(fp4x2(w << 4), sp);
	a[2] = hmul2<0>(fp4x2(w << 8), sp);
	a[3] = hmul2<1>(fp4x2(w), sp);
}

__global__ void decode_check_kernel(int n, int* mismatches) {
	int bad = 0;
	for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
		u32 w = (u32)i * 0x9E3779B1u ^ ((u32)i << 15), x = __funnelshift_l(w, w, 13);
		for (int odd = 0; odd < 2; ++odd) {
			u32 sp = scp(x, odd ? 0x4341u : 0x4240u);
			u32 a[4], b[4];
			dec4_marlin(w, sp, a);
			dec4(muse_spark_fp4::repack(w), sp, b);
			bad += (a[0] != b[0]) | (a[1] != b[1]) | (a[2] != b[2]) | (a[3] != b[3]);
		}
	}
	if (bad) atomicAdd(mismatches, bad);
}

inline int decode_self_test() {
	constexpr int kWords = 1 << 20;
	return muse_spark_fp4::device_check_count<int>(
			[](int* bad) { decode_check_kernel<<<kWords / 1024, 256>>>(kWords, bad); });
}

}  // namespace sglang::small_m_experts

namespace sglang {

struct MuseSparkSmallMExperts {
	static i64 setup() {
		i64 bad = small_m_experts::decode_self_test();
		if (!bad) bad = muse_spark_fp4::self_test();
		return bad;
	}
};

}  // namespace sglang
