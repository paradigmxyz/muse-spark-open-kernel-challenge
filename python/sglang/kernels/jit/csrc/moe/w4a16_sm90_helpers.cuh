// PTX helpers and the u8 blocks' e2m1 decode of the Hopper NVFP4 W4A16 MoE kernels
#pragma once
#include <sgl_kernel/utils.cuh>
#include <cstdint>
namespace sglang::w4a16_sm90 {
SGL_DEVICE uint32_t smem_u32(const void* p) {
	return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
SGL_DEVICE void fence_proxy_async() {
	asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}
SGL_DEVICE void cp_async_mbar_arrive(uint32_t bar) {
	asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(bar) : "memory");
}
SGL_DEVICE bool mbar_try_wait(uint32_t bar, uint32_t parity) {
	uint32_t done;
	asm volatile("{\n" ".reg .pred p;\n" "mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n"
			"selp.u32 %0, 1, 0, p;\n" "}\n" : "=r"(done) : "r"(bar), "r"(parity) : "memory");
	return done != 0;
}
SGL_DEVICE void named_barrier(uint32_t id, uint32_t threads) {
	asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(threads) : "memory");
}
SGL_DEVICE void wgmma_fence() {
	asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}
SGL_DEVICE void wgmma_commit() {
	asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}
template <int kPending> SGL_DEVICE void wgmma_wait() {
	asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(kPending) : "memory");
}
SGL_DEVICE void e2m1x8_to_bf16x2(uint32_t word, uint32_t (&v)[4]) {
	constexpr uint32_t kKeep = 0x81C081C0u;
	v[0] = word & kKeep;
	v[1] = __funnelshift_r(word, word, 3) & kKeep;
	v[2] = __funnelshift_r(word, word, 6) & kKeep;
	v[3] = ((word & 0x001B001Bu) * 0x4108u) & kKeep;
}
SGL_DEVICE void mbar_init(uint32_t bar, uint32_t count) {
	asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(count));
}
SGL_DEVICE void mbar_arrive(uint32_t bar) {
	asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar) : "memory");
}
SGL_DEVICE uint32_t bf16x2_mul(uint32_t a, uint32_t b) {
	uint32_t r;
	asm("mul.rn.bf16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b));
	return r;
}
SGL_DEVICE uint32_t bf16x2_low(uint32_t v) {
	uint32_t r;
	asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %1;\nmov.b32 %0, {l, l};\n}\n" : "=r"(r) : "r"(v));
	return r;
}
SGL_DEVICE uint32_t bf16x2_high(uint32_t v) {
	uint32_t r;
	asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %1;\nmov.b32 %0, {h, h};\n}\n" : "=r"(r) : "r"(v));
	return r;
}
SGL_DEVICE void dequant_fragment(uint32_t word, uint32_t scales, uint32_t (&a)[4]) {
	uint32_t v[4];
	e2m1x8_to_bf16x2(word, v);
	a[0] = bf16x2_mul(v[0], bf16x2_low(scales));
	a[1] = bf16x2_mul(v[1], bf16x2_high(scales));
	a[2] = bf16x2_mul(v[2], bf16x2_low(scales));
	a[3] = bf16x2_mul(v[3], bf16x2_high(scales));
}
SGL_DEVICE float silu_mul(float gate, float up) {
	float e;
	asm("{ mul.ftz.f32 %0, %1, 0fBFB8AA3B; ex2.approx.ftz.f32 %0, %0; }\n" : "=f"(e) : "f"(gate));
	float silu;
	asm("div.approx.ftz.f32 %0, %1, %2;\n" : "=f"(silu) : "f"(gate), "f"(1.0f + e));
	return silu * up;
}
}
