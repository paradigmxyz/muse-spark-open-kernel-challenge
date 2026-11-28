#pragma once

#include "../fp4_repack.cuh"
#include <cstring>
#include <cuda.h>
#include <cuda_bf16.h>
#include <initializer_list>

using tvm::ffi::TensorView;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define SMALL_M_SM90 1
#else
#define SMALL_M_SM90 0
#endif

namespace sglang::muse_spark_fp4_experts {

using TmaMap = CUtensorMap;

SGL_DEVICE u32 su32(const void* p) {
	return (u32)__cvta_generic_to_shared(p);
}
SGL_DEVICE void cpa16(u32 dst, const void* src) {
	asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src) : "memory");
}
SGL_DEVICE u64 evict_first_policy() {
	u64 pol;
	asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
	return pol;
}
SGL_DEVICE u64 evict_last_policy() {
	u64 pol;
	asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(pol));
	return pol;
}
SGL_DEVICE void mbar_init(u32 a, u32 n) {
	asm volatile("mbarrier.init.shared.b64 [%0], %1;\n" ::"r"(a), "r"(n) : "memory");
}
SGL_DEVICE void mbar_arrive(u32 a) {
	asm volatile("{\n.reg .b64 t;\nmbarrier.arrive.shared.b64 t, [%0];\n}\n" ::"r"(a) : "memory");
}
SGL_DEVICE u32 mbar_test(u32 a, u32 ph) {
	u32 r;
#if SMALL_M_SM90
#define FP4_MBAR_TEST "try_wait"
#else
#define FP4_MBAR_TEST "test_wait"
#endif
	asm volatile("{\n.reg .pred p;\nmbarrier." FP4_MBAR_TEST ".parity.shared.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
			: "=r"(r)
			: "r"(a), "r"(ph)
			: "memory");
#undef FP4_MBAR_TEST
	return r;
}
SGL_DEVICE void mbar_wait(u32 a, u32 ph) {
	while (!mbar_test(a, ph)) {
	}
}
SGL_DEVICE void cpa_commit() {
	asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template <int N, bool F>
SGL_DEVICE void cpa_release(u32 a) {
	asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
	if (F) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
	mbar_arrive(a);
}
SGL_DEVICE u32 mbar_test_pair(u32 a, u32 ph) {
	u32 r;
	asm volatile(
			"{\n.reg .pred p, q;\nmbarrier.test_wait.parity.shared.b64 p, [%1], %2;\n"
			"mbarrier.test_wait.parity.shared.b64 q, [%3], %2;\nand.pred p, p, q;\nselp.u32 %0, 1, 0, p;\n}\n"
			: "=r"(r)
			: "r"(a), "r"(ph), "r"(a + 8u)
			: "memory");
	return r;
}
#if SMALL_M_SM90
SGL_DEVICE void mbar_expect(u32 a, u32 bytes) {
	asm volatile("mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%0], %1;\n" ::"r"(a), "r"(bytes) : "memory");
}
SGL_DEVICE void lpd_wait(u32 a, u32 ph) {
	asm volatile("{\n.reg .pred p;\nLPD_WAIT:\nmbarrier.try_wait.parity.shared.b64 p, [%0], %1;\n@!p bra LPD_WAIT;\n}\n"
			:
			: "r"(a), "r"(ph)
			: "memory");
}
SGL_DEVICE u32 lpd_elect() {
	u32 r;
	asm volatile("{\n.reg .pred p;\nelect.sync _|p, 0xffffffff;\nselp.u32 %0, 1, 0, p;\n}\n" : "=r"(r));
	return r;
}
#endif
#define FP4_TMA_OP(N) "cp.async.bulk.tensor." #N "d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
#define FP4_UNPAREN(...) __VA_ARGS__
#define FP4_TMA(N, P, C, T, ...)                                                           \
  SGL_DEVICE void tma##N##d(u32 dst, const TmaMap* map, FP4_UNPAREN P, u32 bar, u64 pol) { \
    asm volatile(FP4_TMA_OP(N) " [%0], [%1, {" C "}], " T ";\n"                            \
        :                                                                                  \
        : "r"(dst), "l"(map), __VA_ARGS__, "r"(bar), "l"(pol)                              \
        : "memory");                                                                       \
  }
FP4_TMA(2, (int a, int b), "%2, %3", "[%4], %5", "r"(a), "r"(b))
FP4_TMA(3, (int a, int b, int c), "%2, %3, %4", "[%5], %6", "r"(a), "r"(b), "r"(c))
FP4_TMA(4, (int a, int b, int c, int d), "%2, %3, %4, %5", "[%6], %7", "r"(a), "r"(b), "r"(c), "r"(d))
FP4_TMA(
		5, (int a, int b, int c, int d, int e), "%2, %3, %4, %5, %6", "[%7], %8", "r"(a), "r"(b), "r"(c), "r"(d), "r"(e))
#undef FP4_TMA
#undef FP4_UNPAREN
SGL_DEVICE void tma_prefetch(const TmaMap* map) {
	asm volatile("prefetch.tensormap [%0];" ::"l"(map) : "memory");
}
SGL_DEVICE void mbar_arrive_expect(u32 a, u32 bytes) {
	asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(a), "r"(bytes) : "memory");
}
SGL_DEVICE void ldsm_x4(u32* r, u32 addr) {
	asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
			: "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
			: "r"(addr));
}
SGL_DEVICE void mma16816(float* c, const u32* a, u32 b0, u32 b1) {
	asm volatile(
			"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
			: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
			: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
template <int kHalf>
SGL_DEVICE u32 hmul2(u32 a, u32 s) {
	bf16x2_t sp = *(const bf16x2_t*)&s;
	bf16x2_t r = __hmul2(*(const bf16x2_t*)&a, kHalf ? __high2bfloat162(sp) : __low2bfloat162(sp));
	return *(const u32*)&r;
}
SGL_DEVICE float bfr(float v) {
	return __bfloat162float(__float2bfloat16_rn(v));
}

SGL_DEVICE void dec4(u32 w, u32 sp, u32* a) {
	u32 r0, r1, r2, r3;
	muse_spark_fp4::dec(w, r0, r1, r2, r3);
	a[0] = hmul2<0>(r0, sp);
	a[1] = hmul2<1>(r2, sp);
	a[2] = hmul2<0>(r1, sp);
	a[3] = hmul2<1>(r3, sp);
}
SGL_DEVICE int warp_prefix_sum(int v, int lane, u32 mask) {
	for (int o = 1; o < 32; o <<= 1) {
		int x = __shfl_up_sync(mask, v, o);
		if (lane >= o) v += x;
	}
	return v;
}
SGL_DEVICE u32 scp(u32 x, u32 sel) {
	return __byte_perm(x, 0u, sel) * 16u + 0x38003800u;
}

SGL_DEVICE u64 wg_desc(u32 addr) {
	return (u64)(addr >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}
SGL_DEVICE void wg_fence() {
#if SMALL_M_SM90
	asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#endif
}
SGL_DEVICE void wg_commit() {
#if SMALL_M_SM90
	asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
#endif
}
template <int N>
SGL_DEVICE void wg_wait() {
#if SMALL_M_SM90
	asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory");
#endif
}
// clang-format off
#define FP4_K8(X)
#define FP4_K16(X) FP4_K8(X) X(4, 5, 6, 7)
#define FP4_K24(X) FP4_K16(X) X(8, 9, 10, 11)
#define FP4_K32(X) FP4_K24(X) X(12, 13, 14, 15)
#define FP4_K40(X) FP4_K32(X) X(16, 17, 18, 19)
#define FP4_K48(X) FP4_K40(X) X(20, 21, 22, 23)
#define FP4_K56(X) FP4_K48(X) X(24, 25, 26, 27)
#define FP4_K64(X) FP4_K56(X) X(28, 29, 30, 31)
#define FP4_K72(X) FP4_K64(X) X(32, 33, 34, 35)
#define FP4_K80(X) FP4_K72(X) X(36, 37, 38, 39)
#define FP4_K88(X) FP4_K80(X) X(40, 41, 42, 43)
#define FP4_K96(X) FP4_K88(X) X(44, 45, 46, 47)
#define FP4_K104(X) FP4_K96(X) X(48, 49, 50, 51)
#define FP4_K112(X) FP4_K104(X) X(52, 53, 54, 55)
#define FP4_K120(X) FP4_K112(X) X(56, 57, 58, 59)
#define FP4_K128(X) FP4_K120(X) X(60, 61, 62, 63)
#define FP4_K160(X) FP4_K128(X) X(64, 65, 66, 67) X(68, 69, 70, 71) X(72, 73, 74, 75) X(76, 77, 78, 79)
#define FP4_K192(X) FP4_K160(X) X(80, 81, 82, 83) X(84, 85, 86, 87) X(88, 89, 90, 91) X(92, 93, 94, 95)
#define FP4_K224(X) FP4_K192(X) X(96, 97, 98, 99) X(100, 101, 102, 103) X(104, 105, 106, 107) X(108, 109, 110, 111)
#define FP4_K256(X) FP4_K224(X) X(112, 113, 114, 115) X(116, 117, 118, 119) X(120, 121, 122, 123) X(124, 125, 126, 127)
#define FP4_OPS(i, j, k, l) ", %" #i ", %" #j ", %" #k ", %" #l
#define FP4_BIND(i, j, k, l) , "+f"(c[i]), "+f"(c[j]), "+f"(c[k]), "+f"(c[l])
#define FP4_ACC(N) "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) FP4_K##N(FP4_BIND)
#define FP4_WGMMA(M, A0, A1, A2, A3, DB, ...) \
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.mma_async.sync.aligned.m64n" #M \
               "k16.f32.bf16.bf16 {%0, %1, %2, %3" FP4_K##M(FP4_OPS) "}, " \
               "{%" #A0 ", %" #A1 ", %" #A2 ", %" #A3 "}, %" #DB ", p, 1, 1, 0;\n}\n" \
               : FP4_ACC(M) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b) __VA_ARGS__)
#define FP4_WG_MMA(M, ...) \
  if constexpr (N == M) { \
    if constexpr (kMem) \
      FP4_WGMMA(M, __VA_ARGS__, : "memory"); \
    else \
      FP4_WGMMA(M, __VA_ARGS__); \
  }
template <int N, bool kMem = false>
SGL_DEVICE void wg_mma(float* c, const u32* a, u64 b) {
#if SMALL_M_SM90
	FP4_WG_MMA(8, 4, 5, 6, 7, 8);
	FP4_WG_MMA(16, 8, 9, 10, 11, 12);
	FP4_WG_MMA(24, 12, 13, 14, 15, 16);
	FP4_WG_MMA(32, 16, 17, 18, 19, 20);
	FP4_WG_MMA(40, 20, 21, 22, 23, 24);
	FP4_WG_MMA(48, 24, 25, 26, 27, 28);
	FP4_WG_MMA(56, 28, 29, 30, 31, 32);
	FP4_WG_MMA(64, 32, 33, 34, 35, 36);
	FP4_WG_MMA(72, 36, 37, 38, 39, 40);
	FP4_WG_MMA(80, 40, 41, 42, 43, 44);
	FP4_WG_MMA(88, 44, 45, 46, 47, 48);
	FP4_WG_MMA(96, 48, 49, 50, 51, 52);
	FP4_WG_MMA(104, 52, 53, 54, 55, 56);
	FP4_WG_MMA(112, 56, 57, 58, 59, 60);
	FP4_WG_MMA(120, 60, 61, 62, 63, 64);
	FP4_WG_MMA(128, 64, 65, 66, 67, 68);
	FP4_WG_MMA(192, 96, 97, 98, 99, 100);
	FP4_WG_MMA(256, 128, 129, 130, 131, 132);
#endif
}
#undef FP4_WG_MMA
#undef FP4_WGMMA
// clang-format on

SGL_DEVICE void pdl_wait() {
#if SMALL_M_SM90
	asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}
SGL_DEVICE void pdl_trigger() {
#if SMALL_M_SM90
	asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}
SGL_DEVICE int ld_acquire(const int* p) {
	int v;
	asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
	return v;
}
SGL_DEVICE u64 globaltimer_ns() {
	u64 t;
	asm volatile("mov.u64 %0, %%globaltimer;\n" : "=l"(t));
	return t;
}

SGL_DEVICE void cpa16z(u32 dst, const void* src, bool live) {
	asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(live ? 16 : 0) : "memory");
}

SGL_DEVICE u32 fp4x2(u32 q) {
	return (q & 0x80008000u) | ((q & 0x70007000u) >> 6);
}

using EncodeFn = decltype(&cuTensorMapEncodeTiled);

inline EncodeFn encode_fn() {
	static const EncodeFn fn = [] {
		void* sym = nullptr;
		cudaDriverEntryPointQueryResult status;
		host::RuntimeDeviceCheck(
				cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &sym, 12000, cudaEnableDefault, &status));
		host::RuntimeCheck(status == cudaDriverEntryPointSuccess && sym != nullptr, "no cuTensorMapEncodeTiled");
		return (EncodeFn)sym;
	}();
	return fn;
}

struct MapDim {
	cuuint64_t extent, stride;
	cuuint32_t box;
};
inline void encode(TmaMap* m, CUtensorMapDataType dt, void* ptr, std::initializer_list<MapDim> dims, const char* what,
		CUtensorMapSwizzle swizzle = CU_TENSOR_MAP_SWIZZLE_NONE) {
	cuuint64_t extent[5], stride[5];
	cuuint32_t box[5], step[5] = {1, 1, 1, 1, 1}, rank = 0;
	for (const MapDim& d : dims) {
		extent[rank] = d.extent;
		if (rank > 0) stride[rank - 1] = d.stride;
		box[rank++] = d.box;
	}
	CUresult rc = encode_fn()(m, dt, rank, ptr, extent, stride, box, step, CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle,
			CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
	host::RuntimeCheck(rc == CUDA_SUCCESS, what, " map rc ", (int)rc);
}

template <typename T>
inline T* data_ptr(View t) {
	return (T*)t.data_ptr();
}

}  // namespace sglang::muse_spark_fp4_experts
