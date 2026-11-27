#pragma once

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

namespace sglang {

namespace device::nvfp4_tile {

inline constexpr uint32_t kPair = 0x81C081C0u;
inline constexpr uint32_t kQuadBits = 0x001B001Bu;
inline constexpr uint32_t kQuadMul = (1u << 3) | (1u << 8) | (1u << 14);
inline constexpr uint32_t kScaleExpBias = static_cast<uint32_t>(127 - 7 - 8 + 126) << 7;

SGL_DEVICE uint32_t scale_rows(uint32_t scale_word, int tile_in_pair) {
	uint32_t v;
	asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(v) : "r"(scale_word), "r"(0u), "r"(tile_in_pair ? 0x4342u : 0x4140u));
	return v * 16u + (kScaleExpBias | (kScaleExpBias << 16));
}

template <int kHalf>
SGL_DEVICE uint32_t bf16x2_mul_half(uint32_t a, uint32_t s) {
	uint32_t d;
	if constexpr (kHalf == 0)
		asm("{\n.reg .b16 l, h;\n.reg .b32 t;\nmov.b32 {l, h}, %2;\nmov.b32 t, {l, l};\nmul.rn.bf16x2 %0, %1, t;\n}\n"
				: "=r"(d)
				: "r"(a), "r"(s));
	else
		asm("{\n.reg .b16 l, h;\n.reg .b32 t;\nmov.b32 {l, h}, %2;\nmov.b32 t, {h, h};\nmul.rn.bf16x2 %0, %1, t;\n}\n"
				: "=r"(d)
				: "r"(a), "r"(s));
	return d;
}

SGL_DEVICE void dequant8_rows(uint32_t w, uint32_t rows, uint32_t (&out)[4]) {
	out[0] = bf16x2_mul_half<0>(w & kPair, rows);
	out[1] = bf16x2_mul_half<1>(__funnelshift_r(w, w, 3) & kPair, rows);
	out[2] = bf16x2_mul_half<0>(__funnelshift_r(w, w, 6) & kPair, rows);
	out[3] = bf16x2_mul_half<1>(((w & kQuadBits) * kQuadMul) & kPair, rows);
}

SGL_DEVICE uint32_t smem_u32(const void* p) {
	return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

SGL_DEVICE void mbar_wait(uint32_t bar, uint32_t parity) {
	asm volatile("{\n.reg .pred p;\nW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W_%=;\n}\n"
							 ::"r"(bar), "r"(parity) : "memory");
}

SGL_DEVICE void mbar_init(uint32_t bar, uint32_t count) {
	asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(count) : "memory");
}

SGL_DEVICE void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
	asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(bytes) : "memory");
}

SGL_DEVICE int load_acquire_gpu(const int32_t* p) {
	int v;
	asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
	return v;
}

SGL_DEVICE void mma16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
	asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
			"{%0, %1, %2, %3};\n"
			: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
			: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

}

using TensorView = tvm::ffi::TensorView;

namespace host::nvfp4_tile {

template <typename T>
inline T* ptr(const TensorView& t) {
	return static_cast<T*>(t.data_ptr());
}

template <typename... Kernel>
inline int sm_count(int device, int smem, Kernel... kernels) {
	(RuntimeDeviceCheck(cudaFuncSetAttribute(kernels, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)), ...);
	int n = 0;
	RuntimeDeviceCheck(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, device));
	return n;
}

inline bool bank_ok(int64_t experts, const TensorView& w13, const TensorView& s13, const TensorView& w2, const TensorView& s2) {
	const auto bytes = [](const TensorView& t) { return t.is_contiguous() ? t.numel() * t.dtype().bits / 8 : int64_t{-1}; };
	constexpr int64_t kW = 4096 * 4096 / 2;
	return bytes(w13) == 2 * experts * kW && bytes(s13) == experts * kW / 4 && bytes(w2) == experts * kW &&
				 bytes(s2) == experts * kW / 8;
}

}

}
