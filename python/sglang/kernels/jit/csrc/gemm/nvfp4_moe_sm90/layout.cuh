#pragma once
#include <sgl_kernel/utils.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <cstdint>
namespace sglang::device::nvfp4_moe_sm90 {
#define NM_DEVICE __device__ __forceinline__
constexpr int kSlabRows = 16;
constexpr int kGroupRows = 256;
constexpr int kChunkK = 64;
constexpr int kUnitBytes = 512;
constexpr int kUnitScaleBytes = 64;
constexpr int kGroupChunkBytes = 16 * kUnitBytes;
constexpr int kGroupChunkScaleBytes = 16 * kUnitScaleBytes;
NM_DEVICE uint32_t rotr(uint32_t x, int s) {
	return __funnelshift_r(x, x, s);
}
NM_DEVICE uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
	uint32_t r;
	asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
	return r;
}
NM_DEVICE uint32_t hmul2_lo(uint32_t a, uint32_t s) {
	uint32_t r;
	asm("{\n.reg .b16 l, h;\n.reg .b32 d;\nmov.b32 {l, h}, %2;\nmov.b32 d, {l, l};\nmul.rn.bf16x2 %0, %1, d;\n}" : "=r"(r) : "r"(a), "r"(s));
	return r;
}
NM_DEVICE uint32_t hmul2_hi(uint32_t a, uint32_t s) {
	uint32_t r;
	asm("{\n.reg .b16 l, h;\n.reg .b32 d;\nmov.b32 {l, h}, %2;\nmov.b32 d, {h, h};\nmul.rn.bf16x2 %0, %1, d;\n}" : "=r"(r) : "r"(a), "r"(s));
	return r;
}
NM_DEVICE uint32_t decode_scales(uint2 bytes, int step, uint32_t sixteen) {
	const uint32_t w = step < 2 ? bytes.x : bytes.y;
	return prmt(w, 0u, (step & 1) ? 0x4342u : 0x4140u) * sixteen + 0x3F803F80u;
}
NM_DEVICE void decode_fragment(uint32_t q, uint32_t scales, uint32_t mul, uint32_t* a) {
	constexpr uint32_t P = 0x81C081C0u;
	a[0] = hmul2_lo(q & P, scales);
	a[1] = hmul2_hi(rotr(q, 3) & P, scales);
	a[2] = hmul2_lo(rotr(q, 6) & P, scales);
	a[3] = hmul2_hi(((q & 0x001B001Bu) * mul) & P, scales);
}
NM_DEVICE __nv_bfloat162 scale_pair(const float* acc, __nv_bfloat162 gs) {
	return __hmul2(__floats2bfloat162_rn(acc[0], acc[1]), gs);
}
NM_DEVICE __nv_bfloat16 silu_mul(float gate, __nv_bfloat16 up) {
	return __float2bfloat16(gate / (1.0f + expf(-gate)) * __bfloat162float(up));
}
NM_DEVICE uint32_t smem_u32(const void* p) {
	return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
NM_DEVICE void mbar_init(uint32_t bar, uint32_t count) {
	asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
NM_DEVICE void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
	asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
NM_DEVICE void mbar_arrive(uint32_t bar) {
	asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}
NM_DEVICE void mbar_wait(uint32_t bar, uint32_t phase) {
	uint32_t done = 0;
	while (!done) {
		asm volatile( "{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}" : "=r"(done) : "r"(bar), "r"(phase) : "memory");
	}
}
NM_DEVICE void fence_barrier_init() {
	asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
NM_DEVICE void bulk_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
	asm volatile( "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
NM_DEVICE uint64_t evict_first_policy() {
	uint64_t policy;
	asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
	return policy;
}
NM_DEVICE void bulk_load_once(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t policy) {
	asm volatile( "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;" ::
					"r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(policy) : "memory");
}
NM_DEVICE void tma_load_2d(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1) {
	asm volatile( "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];" ::"r"( dst), "l"(map), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
NM_DEVICE uint32_t cluster_ctarank() {
	uint32_t r;
	asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
	return r;
}
NM_DEVICE void cluster_sync() {
	asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
NM_DEVICE void mbar_arrive_cta(uint32_t bar, uint32_t rank) {
	asm volatile( "{\n.reg .b32 r;\nmapa.shared::cluster.u32 r, %0, %1;\nmbarrier.arrive.shared::cluster.b64 _, [r];\n}" ::"r"(bar), "r"(rank) : "memory");
}
NM_DEVICE void st_cluster(uint32_t addr, uint32_t rank, int v) {
	asm volatile("{\n.reg .b32 r;\nmapa.shared::cluster.u32 r, %0, %1;\nst.shared::cluster.u32 [r], %2;\n}" ::"r"(addr), "r"(rank), "r"(v) : "memory");
}
NM_DEVICE void mbar_arrive_release_cta(uint32_t bar, uint32_t rank) {
	asm volatile( "{\n.reg .b32 r;\nmapa.shared::cluster.u32 r, %0, %1;\nmbarrier.arrive.release.cluster.shared::cluster.b64 _, [r];\n}" ::
					"r"(bar), "r"(rank) : "memory");
}
NM_DEVICE void mbar_wait_acquire_cluster(uint32_t bar, uint32_t phase) {
	uint32_t done = 0;
	while (!done) {
		asm volatile( "{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}" : "=r"(done) : "r"(bar), "r"(phase) : "memory");
	}
}
NM_DEVICE void tma_load_2d_multicast(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1, uint16_t mask) {
	asm volatile( "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], " "[%4], %5;" ::"r"(dst), "l"(map), "r"(c0), "r"(c1), "r"(bar), "h"(mask) : "memory");
}
NM_DEVICE void named_bar_sync(int id, int threads) {
	asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(threads) : "memory");
}
NM_DEVICE uint4 lds_u32x4(uint32_t addr) {
	uint4 v;
	asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr));
	return v;
}
NM_DEVICE uint2 lds_u32x2(uint32_t addr) {
	uint2 v;
	asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(addr));
	return v;
}
NM_DEVICE int ld_acquire(const int32_t* ptr) {
	int v;
	asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
	return v;
}
NM_DEVICE void wgmma_fence() {
	asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
}
NM_DEVICE void wgmma_commit() {
	asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
}
template <int N> NM_DEVICE void wgmma_wait() {
	asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory");
}
NM_DEVICE void reg_fence(float& r) {
	asm volatile("" : "+f"(r)::"memory");
}
NM_DEVICE void reg_fence(uint32_t& r) {
	asm volatile("" : "+r"(r)::"memory");
}
NM_DEVICE void ldsm_x4(uint32_t addr, uint32_t* r) {
	asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
NM_DEVICE void mma_16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
	asm volatile( "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, " "{%0, %1, %2, %3};" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
template <int M, typename T> NM_DEVICE void keep_regs(T* r) {
#pragma unroll
	for (int i = 0; i < M; ++i) reg_fence(r[i]);
}
template <int R> NM_DEVICE void reg_alloc() {
	asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(R));
}
template <int R> NM_DEVICE void reg_dealloc() {
	asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(R));
}
NM_DEVICE uint64_t make_desc_b(uint32_t saddr) {
	uint64_t desc = 0;
	desc |= static_cast<uint64_t>((saddr & 0x3FFFF) >> 4);
	desc |= static_cast<uint64_t>(1) << 16;
	desc |= static_cast<uint64_t>(1024 >> 4) << 32;
	desc |= static_cast<uint64_t>(1) << 62;
	return desc;
}
#define NM_ACC8(i) "+f"(d[i + 0]), "+f"(d[i + 1]), "+f"(d[i + 2]), "+f"(d[i + 3]), \
		"+f"(d[i + 4]), "+f"(d[i + 5]), "+f"(d[i + 6]), "+f"(d[i + 7])
template <int N> NM_DEVICE void wgmma_rs(float* d, const uint32_t* a, uint64_t desc_b);
template <> NM_DEVICE void wgmma_rs<16>(float* d, const uint32_t* a, uint64_t desc_b) {
	asm volatile( "{\nwgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, " "{%8, %9, %10, %11}, %12, 1, 1, 1, 0;\n}\n" : NM_ACC8(0) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc_b));
}
template <> NM_DEVICE void wgmma_rs<32>(float* d, const uint32_t* a, uint64_t desc_b) {
	asm volatile( "{\nwgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, " "%12, %13, %14, %15}, {%16, %17, %18, %19}, %20, 1, 1, 1, 0;\n}\n" : NM_ACC8(0), NM_ACC8(8) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc_b));
}
template <> NM_DEVICE void wgmma_rs<64>(float* d, const uint32_t* a, uint64_t desc_b) {
	asm volatile( "{\n" "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 " "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, " "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, " "{%32, %33, %34, %35}, %36, 1, 1, 1, 0;\n" "}\n" : NM_ACC8(0), NM_ACC8(8), NM_ACC8(16), NM_ACC8(24) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc_b));
}
template <> NM_DEVICE void wgmma_rs<128>(float* d, const uint32_t* a, uint64_t desc_b) {
	asm volatile( "{\n" "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 " "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, " "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, " "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, "
			"%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, " "{%64, %65, %66, %67}, %68, 1, 1, 1, 0;\n" "}\n" : NM_ACC8(0), NM_ACC8(8), NM_ACC8(16), NM_ACC8(24), NM_ACC8(32), NM_ACC8(40), NM_ACC8(48), NM_ACC8(56) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc_b));
}
template <> NM_DEVICE void wgmma_rs<48>(float* d, const uint32_t* a, uint64_t desc_b) {
	asm volatile( "{\nwgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, " "%12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, 1, 1, 1, 0;\n}\n" : NM_ACC8(0), NM_ACC8(8), NM_ACC8(16) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc_b));
}
template <> NM_DEVICE void wgmma_rs<80>(float* d, const uint32_t* a, uint64_t desc_b) {
	asm volatile( "{\nwgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, " "%12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, " "%34, %35, %36, %37, %38, %39}, {%40, %41, %42, %43}, %44, 1, 1, 1, 0;\n}\n" : NM_ACC8(0), NM_ACC8(8), NM_ACC8(16), NM_ACC8(24), NM_ACC8(32)
			: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc_b));
}
template <> NM_DEVICE void wgmma_rs<96>(float* d, const uint32_t* a, uint64_t desc_b) {
	asm volatile( "{\nwgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, " "%12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, " "%34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47}, {%48, %49, %50, %51}, %52, 1, 1, 1, " "0;\n}\n"
			: NM_ACC8(0), NM_ACC8(8), NM_ACC8(16), NM_ACC8(24), NM_ACC8(32), NM_ACC8(40) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc_b));
}
template <> NM_DEVICE void wgmma_rs<112>(float* d, const uint32_t* a, uint64_t desc_b) {
	asm volatile( "{\nwgmma.mma_async.sync.aligned.m64n112k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, " "%12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, " "%34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, " "%55}, {%56, %57, %58, %59}, %60, 1, 1, 1, 0;\n}\n"
			: NM_ACC8(0), NM_ACC8(8), NM_ACC8(16), NM_ACC8(24), NM_ACC8(32), NM_ACC8(40), NM_ACC8(48) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc_b));
}
#undef NM_ACC8
}
namespace sglang::host::nvfp4_moe_sm90 {
using TV = const tvm::ffi::TensorView;
template <typename T> T* ptr(TV t) {
	return static_cast<T*>(t.data_ptr());
}
inline CUtensorMap make_act_map(void* base, int64_t rows, int64_t cols, int box_rows) {
	static const auto encode = [] {
		void* fn = nullptr;
		cudaDriverEntryPointQueryResult status;
		RuntimeDeviceCheck( cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &status));
		RuntimeCheck(status == cudaDriverEntryPointSuccess && fn != nullptr, "cuTensorMapEncodeTiled is unavailable");
		return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(fn);
	}();
	CUtensorMap map;
	const cuuint64_t dims[2] = {static_cast<cuuint64_t>(cols), static_cast<cuuint64_t>(rows)};
	const cuuint64_t strides[1] = {static_cast<cuuint64_t>(cols) * 2};
	const cuuint32_t box[2] = {64, static_cast<cuuint32_t>(box_rows)};
	const cuuint32_t elem_strides[2] = {1, 1};
	const CUresult res = encode( &map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, base, dims, strides, box, elem_strides, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
	RuntimeCheck(res == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", static_cast<int>(res));
	return map;
}
}
