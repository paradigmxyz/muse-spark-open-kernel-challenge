#pragma once
#include <sgl_kernel/utils.cuh>
#include <cstdint>
#include <utility>
#include <cute/arch/mma_sm90.hpp>
namespace sglang::w4a16_sm90 {
template <int N, class D, size_t... I>
SGL_DEVICE void wgmma_rs_atom(D& d, const uint32_t (&a)[4], uint64_t desc, std::index_sequence<I...>) {
	using namespace cute;
	using Atom = decltype(SM90::GMMA::rs_op_selector<bfloat16_t, bfloat16_t, float, Shape<_64, Int<N>, _16>>());
	Atom::fma(a[0], a[1], a[2], a[3], desc, reinterpret_cast<float*>(&d)[I]...);
}
template <int N, class D>
SGL_DEVICE void wgmma_rs(D& d, const uint32_t (&a)[4], uint64_t desc) {
	wgmma_rs_atom<N>(d, a, desc, std::make_index_sequence<N / 2>{});
}
SGL_DEVICE int ld_acquire(const int* p) {
	int v;
	asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
	return v;
}
SGL_DEVICE uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
SGL_DEVICE void cp_async_mbar_arrive(uint32_t bar) { asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(bar) : "memory"); }
SGL_DEVICE bool mbar_try_wait(uint32_t bar, uint32_t parity) {
	uint32_t done;
	asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
	  : "=r"(done)
	  : "r"(bar), "r"(parity)
	  : "memory");
	return done != 0;
}
SGL_DEVICE void named_barrier(uint32_t id, uint32_t threads) { asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(threads) : "memory"); }
SGL_DEVICE void mbar_init(uint32_t bar, uint32_t count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(count)); }
SGL_DEVICE void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar) : "memory"); }
SGL_DEVICE uint32_t lds32(uint32_t a) {
	uint32_t v;
	asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a) : "memory");
	return v;
}
SGL_DEVICE void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
SGL_DEVICE void cp_wait() {
	asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}
SGL_DEVICE float ex2f(float x) {
	float y;
	asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
	return y;
}
SGL_DEVICE uint32_t pk_bf16(float lo, float hi) {
	uint32_t d;
	asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(hi), "f"(lo));
	return d;
}
SGL_DEVICE void wgmma_e4m3_n64(float* d, const uint32_t* a, uint64_t db, int scale_d) {
#define SM90_D8(i) "+f"(d[i]), "+f"(d[i + 1]), "+f"(d[i + 2]), "+f"(d[i + 3]), "+f"(d[i + 4]), "+f"(d[i + 5]), "+f"(d[i + 6]), "+f"(d[i + 7])
	asm volatile(
	  "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
	  "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
	  "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
	  "{%32, %33, %34, %35}, %36, p, 1, 1;\n}"
	  : SM90_D8(0), SM90_D8(8), SM90_D8(16), SM90_D8(24)
	  : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(scale_d));
#undef SM90_D8
}
SGL_DEVICE float quad_max(float x) {
	x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 1));
	return fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 2));
}
SGL_DEVICE float quad_sum(float x) {
	x += __shfl_xor_sync(0xffffffffu, x, 1);
	return x + __shfl_xor_sync(0xffffffffu, x, 2);
}
SGL_DEVICE uint32_t bf16x2_mul(uint32_t a, uint32_t b) {
	uint32_t r;
	asm("mul.rn.bf16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b));
	return r;
}
SGL_DEVICE void e2m1x8_to_bf16x2(uint32_t word, uint32_t (&v)[4]) {
	constexpr uint32_t kKeep = 0x81C081C0u;
	v[0] = word & kKeep;
	v[1] = __funnelshift_r(word, word, 3) & kKeep;
	v[2] = __funnelshift_r(word, word, 6) & kKeep;
	v[3] = ((word & 0x001B001Bu) * 0x4108u) & kKeep;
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
}  // namespace sglang::w4a16_sm90
