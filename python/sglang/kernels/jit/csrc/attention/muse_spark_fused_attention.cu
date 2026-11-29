// Fused attention for Muse Spark speculative-verify steps on Hopper (SM90a).
//
// One launch per attention layer replaces the stock sequence between the QKV
// projection and o_proj:
//   FusedQKNorm (+ interleaved RoPE on sliding-window layers) -> FP8 store of the
//   new K/V rows -> q to FP8 -> FA3 paged attention -> per-head RMSNorm x sigmoid(gate).
//
// Scope (checked by the Python wrapper): 16 query heads and 2 KV heads per rank,
// head_dim 64, FP8 E4M3 KV cache with unit scales, page size 1, 1 <= batch <= 32,
// and q_len 8 / 16 (verify, causal inside the block). Sliding-window layers
// attend to the last 2048 positions with RoPE; full layers to the whole context.
//
// Numerics follow the stock path stage by stage: q and k are RMS-normalised in FP32, rounded
// to BF16 (around the rotation on sliding layers, with the same cos/sin cache rows), then cast
// to E4M3; v is cast from BF16 to E4M3. Q.K^T and P.V run on E4M3 tensor cores with FP32
// accumulators. The softmax is FA3's online softmax (hopper/softmax.h with Max_offset 8), per
// key tile: running row maximum of the FP32 scores, P = 2^(s * scale - (max * scale - 8)) in
// FP32, row sums of the FP32 P, P rounded to nearest E4M3 for P.V, accumulators rescaled when
// the maximum rises. Partial results of a split key range stay FP32. The attention output is
// rounded to BF16, as FA3 returns it, before the output norm and gate. Every cached key in the
// window or context is read.
// What differs from FA3 is the tiling: steps of 32 (full layers) or 64 keys in ascending
// order, the new tokens in a tile of their own (full layers), and how a request's keys are
// split into partials (FA3 derives its own split count from the batch). The running maximum
// that scales a tile before the E4M3 rounding and the summation order are therefore not
// FA3's, as they are not between two FA3 split counts.
//
// The kernels (full_verify_kernel, sliding_verify_kernel; described where they are defined) write
// the new K/V rows to the cache themselves.

#include <ATen/cuda/CUDAContext.h>
#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include <torch/extension.h>

namespace muse_attn {

constexpr int D = 64;  // head_dim
constexpr int HQ = 16;  // query heads per rank
constexpr int HKV = 2;  // kv heads per rank
constexpr int ROW_BYTES = HKV * D;  // one cache row (both kv heads), E4M3
constexpr int MAX_BATCH = 32;  // one warp holds the per-request schedule
constexpr int TILE = 64;  // keys per tile
constexpr int ROWB = 128;  // bytes of a tile row holding both kv heads
constexpr int STAGE_BYTES = 2 * TILE * ROWB;  // K tile then V tile
constexpr int H_ROWB = 64;  // bytes of a tile row holding one kv head
constexpr int VT_BYTES = 64 * H_ROWB;  // V^T [64 dims][64 keys]
constexpr float NEG_INF = -__builtin_huge_valf();  // masked scores and the maximum of a row without keys, as in FA3
constexpr float RMS_EPS = 1e-5f;
constexpr unsigned FULLMASK = 0xffffffffu;
constexpr uint32_t SEL_EVEN = 0x6420u;  // prmt: bytes 0, 2 of a then 0, 2 of b
constexpr uint32_t SEL_ODD = 0x7531u;

struct Params {
	const __nv_bfloat16* qkv;  // [tokens, qkv_stride]: q (16 x 64) | k (2 x 64) | v (2 x 64) | gate (16 x 64)
	const int64_t* positions;  // [tokens] RoPE positions (sliding layers)
	const float* cos_sin;  // [max_position, 64] FP32: cos (32) | sin (32)
	const int* cache_seqlens;  // [batch] cached tokens including this step's
	const int* page_table;  // [batch, page_table_stride] cache row of each position (page size 1)
	const int64_t* cache_loc;  // [tokens] cache row of each new token
	uint8_t* k_cache;  // [rows, 2 x 64] E4M3
	uint8_t* v_cache;
	float* part_ml;  // split-KV partials (full layers): [slot][row][maximum, row sum] and
	float* part_o;  // [slot][row][64] numerators, FP32
	int* counters;  // zero between launches (each launch resets what it used)
	__nv_bfloat16* out;  // [tokens, 16 x 64]
	int qkv_stride, page_table_stride, batch, window;
	int qk_tree;
	int norm_v16;
	float scale_log2;  // softmax scale x log2(e)
};

// Small helpers
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float bf16_round(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
	uint32_t d;
	asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
	return d;
}
// 16-B chunk `chunk` of row `row`: 128-B rows (both heads) and 64-B rows (one head) in the swizzled layouts wgmma reads
__device__ __forceinline__ int swz128(int row, int chunk) { return row * 128 + ((chunk ^ (row & 7)) << 4); }
__device__ __forceinline__ int swz64(int row, int chunk) { return row * H_ROWB + ((chunk ^ ((row >> 1) & 3)) << 4); }

__device__ __forceinline__ void cp16(uint32_t smem, const void* g) {
	asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem), "l"(g) : "memory");
}
__device__ __forceinline__ void cp16_zfill(uint32_t smem, const void* g, int bytes) {  // bytes 0: zero fill
	asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n" :: "r"(smem), "l"(g), "r"(bytes) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }

__device__ __forceinline__ void mbar_init(uint32_t b, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(b), "r"(n) : "memory"); }
__device__ __forceinline__ void mbar_cp_arrive(uint32_t b) { asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(b) : "memory"); }
__device__ __forceinline__ void mbar_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(b) : "memory"); }
__device__ __forceinline__ bool mbar_test(uint32_t b, uint32_t parity) {  // non-blocking phase test
	uint32_t ok;
	asm volatile("{\n.reg .pred q;\nmbarrier.try_wait.parity.shared::cta.b64 q, [%1], %2;\nselp.u32 %0, 1, 0, q;\n}\n"
							 : "=r"(ok) : "r"(b), "r"(parity) : "memory");
	return ok != 0;
}
__device__ __forceinline__ void mbar_wait(uint32_t b, uint32_t parity) {  // bounded: a protocol fault traps instead of hanging
	for (int n = 0; !mbar_test(b, parity); ++n)
		if (n > (1 << 24)) __trap();
}

__device__ __forceinline__ int atom_add_acq_rel(int* p, int v) {
	int o;
	asm volatile("atom.add.acq_rel.gpu.s32 %0, [%1], %2;" : "=r"(o) : "l"(p), "r"(v) : "memory");
	return o;
}
__device__ __forceinline__ int ld_acquire(const int* p) {
	int v;
	asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
	return v;
}

__device__ __forceinline__ uint32_t pack_e4m3x4(float a, float b, float c, float d) {
	unsigned short lo, hi;
	asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(lo) : "f"(b), "f"(a));
	asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(hi) : "f"(d), "f"(c));
	return (uint32_t)lo | ((uint32_t)hi << 16);
}
__device__ __forceinline__ uint4 pack_e4m3x16(const float* v) {
	return make_uint4(pack_e4m3x4(v[0], v[1], v[2], v[3]), pack_e4m3x4(v[4], v[5], v[6], v[7]),
										pack_e4m3x4(v[8], v[9], v[10], v[11]), pack_e4m3x4(v[12], v[13], v[14], v[15]));
}
// 8 bf16 values (two 16-B words) -> floats
__device__ __forceinline__ void unpack_bf16x16(uint4 w0, uint4 w1, float* v) {
	const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&w0);
	const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&w1);
#pragma unroll
	for (int q = 0; q < 4; ++q) {
		v[2 * q] = __low2float(p0[q]); v[2 * q + 1] = __high2float(p0[q]);
		v[8 + 2 * q] = __low2float(p1[q]); v[8 + 2 * q + 1] = __high2float(p1[q]);
	}
}
__device__ __forceinline__ float sigmoid(float x) { return 1.f / (1.f + __expf(-x)); }
// The attention output row (numerator o, row sum l) spread over 16 threads (4 dims each): normalised and rounded to BF16
// as FA3 returns it, then RMSNorm times sigmoid(gate); 64-bit store of 4 bf16. The squares (exact) are added in the order
// of the stock kernel (norm_gate.cuh): in dim order per lane, then xor 8, 4, 2, 1; with v16 (more tokens than SMs, its
// 16-byte vectors) the odd lane of a pair continues the even lane's sum over 8 dims, then xor 8, 4, 2 over odd lanes.
// Every lane of the warp must call it (shuffles); `store` predicates the write.
__device__ __forceinline__ void store_gated_row4(float4 o, float l, uint2 gate, bool v16, __nv_bfloat16* dst, bool store = true) {
	const float inv = (l == 0.f || l != l) ? 0.f : 1.f / l;
	o.x = bf16_round(o.x * inv); o.y = bf16_round(o.y * inv); o.z = bf16_round(o.z * inv); o.w = bf16_round(o.w * inv);
	float ss = __shfl_xor_sync(FULLMASK, o.x * o.x + o.y * o.y + o.z * o.z + o.w * o.w, 1);
	ss = (v16 ? ss : 0.f) + o.x * o.x + o.y * o.y + o.z * o.z + o.w * o.w;
	ss += __shfl_xor_sync(FULLMASK, ss, 8); ss += __shfl_xor_sync(FULLMASK, ss, 4); ss += __shfl_xor_sync(FULLMASK, ss, 2);
	const float t = __shfl_xor_sync(FULLMASK, ss, 1);
	ss = !v16 ? ss + t : (threadIdx.x & 1) ? ss : t;
	const float rn = rsqrtf(ss / D + RMS_EPS);
	const __nv_bfloat162 g0 = *reinterpret_cast<const __nv_bfloat162*>(&gate.x), g1 = *reinterpret_cast<const __nv_bfloat162*>(&gate.y);
	const __nv_bfloat162 y0 = __floats2bfloat162_rn(o.x * rn * sigmoid(__low2float(g0)), o.y * rn * sigmoid(__high2float(g0)));
	const __nv_bfloat162 y1 = __floats2bfloat162_rn(o.z * rn * sigmoid(__low2float(g1)), o.w * rn * sigmoid(__high2float(g1)));
	if (store) *reinterpret_cast<uint2*>(dst) = make_uint2(*reinterpret_cast<const uint32_t*>(&y0), *reinterpret_cast<const uint32_t*>(&y1));
}

// Tensor-core wrappers
__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
	asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void stmatrix_x4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
	asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" : : "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }

// K-major shared-memory descriptors: 128-B swizzle (8-row groups 1024 B apart) and 64-B swizzle (512 B apart)
__device__ __forceinline__ uint64_t make_desc_sw128(uint32_t smem_addr) {
	return (uint64_t)((smem_addr & 0x3FFFFu) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ uint64_t make_desc_sw64(uint32_t smem_addr) {
	return (uint64_t)((smem_addr & 0x3FFFFu) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}

// The wgmma accumulators are asynchronously written registers: these empty asm statements pin them between the
// wgmma issue and wg_wait so the compiler does not move their reads or writes across.
#define FENCE_ACC32(d) asm volatile("" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), \
																		"+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), \
																		"+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), \
																		"+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]) : : "memory")

// D(64x64, f32) (+)= A(64x32 e4m3, registers) . B(32x64 e4m3, smem): the Q.K^T scores of a 64-key tile, and P.V.
// A thread holds, for each group nt of 8 columns, d[4 nt ..] = rows lo, lo, hi, hi x columns 8 nt + 2 t4, + 1.
__device__ __forceinline__ void wgmma_64x64x32_e4m3(float* d, const uint32_t* a, uint64_t desc, int scale_d) {
	asm volatile(
			"{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
			"wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
			"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
			"{%32,%33,%34,%35}, %36, p, 1, 1;\n}\n"
			: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
				"+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
				"+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
				"+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
			: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}
#define FENCE_ACC16(d) asm volatile("" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), \
																		"+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]) : : "memory")
// D(64x32, f32) (+)= A(64x32 e4m3, registers) . B(32x32 e4m3, smem): the Q.K^T scores of 32 keys
__device__ __forceinline__ void wgmma_64x32x32_e4m3(float* d, const uint32_t* a, uint64_t desc, int scale_d) {
	asm volatile(
			"{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
			"wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 "
			"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
			"{%16,%17,%18,%19}, %20, p, 1, 1;\n}\n"
			: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
				"+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
			: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}
// Q.K^T of the L new keys of a verify block (L = 8 or 16): D(64xL, f32), 4 accumulators per 8 keys
template <int L>
__device__ __forceinline__ void wgmma_new_block(float* d, const uint32_t* a, uint64_t desc, int scale_d) {
	if constexpr (L == 16) {
		asm volatile(
				"{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
				"wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, p, 1, 1;\n}\n"
				: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
				: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
	} else {
		asm volatile(
				"{\n.reg .pred p;\nsetp.ne.b32 p, %9, 0;\n"
				"wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, p, 1, 1;\n}\n"
				: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
	}
}
#define FENCE_NEW(d) do { asm volatile("" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : : "memory"); \
													if (NB > 4) asm volatile("" : "+f"(d[NB - 4]), "+f"(d[NB - 3]), "+f"(d[NB - 2]), "+f"(d[NB - 1]) : : "memory"); } while (0)

// Pieces shared by the verify kernels (wgmma layout: row 16 mt + g = (token 2 mt, head g), + 8 = (token 2 mt + 1, head g))
// The score -> probability step is FA3's online softmax (hopper/softmax.h, Max_offset 8, Check_inf) on FP32 scores,
// one key tile at a time; masked scores are -inf.

// max_get_scale: the factor exp2((prev - cur) * scale) that rescales a row's sums and accumulators when its maximum
// rises from `prev` to `cur` (0 for a row that had no key yet); also the weight of a partial with maximum `prev` in a
// merge at maximum `cur`.
__device__ __forceinline__ float max_scale(float prev, float cur, float scale) {
	return ex2((prev - (cur == NEG_INF ? 0.f : cur)) * scale);
}
// reduce_max: fold a thread's `n` scores of a row pair ([4 i ..] = lo, lo, hi, hi) into its maxima
__device__ __forceinline__ void thread_max(const float* sc, int n, float& m_lo, float& m_hi) {
#pragma unroll
	for (int i = 0; i < n; i += 4) { m_lo = fmaxf(m_lo, fmaxf(sc[i], sc[i + 1])); m_hi = fmaxf(m_hi, fmaxf(sc[i + 2], sc[i + 3])); }
}
// the tile maxima (thread values tm_*, reduced over the 4 threads of a row) join the running maxima mx_*; the row
// sums l_* and the 32 accumulators are rescaled (max_get_scale + rescale_o). FA3 rescales at every tile; a row whose
// maximum did not move is rescaled by exp2(0) = 1, so with SKIP_UNMOVED the rescale runs only when a row of the warp moved.
template <bool SKIP_UNMOVED>
__device__ __forceinline__ void raise_max(float tm_lo, float tm_hi, float scale, float& mx_lo, float& mx_hi, float& l_lo, float& l_hi, float* acc) {
	tm_lo = fmaxf(tm_lo, __shfl_xor_sync(FULLMASK, tm_lo, 2)); tm_lo = fmaxf(tm_lo, __shfl_xor_sync(FULLMASK, tm_lo, 1));
	tm_hi = fmaxf(tm_hi, __shfl_xor_sync(FULLMASK, tm_hi, 2)); tm_hi = fmaxf(tm_hi, __shfl_xor_sync(FULLMASK, tm_hi, 1));
	const float nm_lo = fmaxf(mx_lo, tm_lo), nm_hi = fmaxf(mx_hi, tm_hi);
	if (!SKIP_UNMOVED || __any_sync(FULLMASK, nm_lo != mx_lo || nm_hi != mx_hi)) {
		const float a_lo = max_scale(mx_lo, nm_lo, scale), a_hi = max_scale(mx_hi, nm_hi, scale);
		l_lo *= a_lo; l_hi *= a_hi;
#pragma unroll
		for (int i = 0; i < 32; i += 4) { acc[i] *= a_lo; acc[i + 1] *= a_lo; acc[i + 2] *= a_hi; acc[i + 3] *= a_hi; }
	}
	mx_lo = nm_lo; mx_hi = nm_hi;
}
// scale_apply_exp2 + reduce_sum: `n` scores of a row pair -> P = exp2(s * scale - (max * scale - 8)) (the row maximum
// maps to 2^8), added to the thread's row sums before any rounding. P gets its own registers: ptxas serialises the wgmma
// pipeline when other instructions write a wgmma's accumulator registers.
__device__ __forceinline__ void scores_to_p(const float* sc, float* pr, int n, float scale, float mx_lo, float mx_hi, float& l_lo, float& l_hi) {
	const float ms_lo = (mx_lo == NEG_INF ? 0.f : mx_lo * scale) - 8.f, ms_hi = (mx_hi == NEG_INF ? 0.f : mx_hi * scale) - 8.f;
#pragma unroll
	for (int i = 0; i < n; i += 4) {
		pr[i] = ex2(sc[i] * scale - ms_lo); pr[i + 1] = ex2(sc[i + 1] * scale - ms_lo);
		pr[i + 2] = ex2(sc[i + 2] * scale - ms_hi); pr[i + 3] = ex2(sc[i + 3] * scale - ms_hi);
		l_lo += pr[i]; l_lo += pr[i + 1]; l_hi += pr[i + 2]; l_hi += pr[i + 3];
	}
}
// scores_to_p and p_fragment of one 32-key step (16 scores), one fragment word at a time: same values, same row-sum order
__device__ __forceinline__ void scores_to_fragment(const float* sc, float scale, float mx_lo, float mx_hi, float& l_lo, float& l_hi, uint32_t* pf) {
	const float ms_lo = (mx_lo == NEG_INF ? 0.f : mx_lo * scale) - 8.f, ms_hi = (mx_hi == NEG_INF ? 0.f : mx_hi * scale) - 8.f;
#pragma unroll
	for (int w = 0; w < 2; ++w) {
		const float* q = sc + 8 * w;
		const float a0 = ex2(q[0] * scale - ms_lo), a1 = ex2(q[1] * scale - ms_lo), a2 = ex2(q[4] * scale - ms_lo), a3 = ex2(q[5] * scale - ms_lo);
		l_lo += a0; l_lo += a1; l_lo += a2; l_lo += a3;
		pf[2 * w] = pack_e4m3x4(a0, a1, a2, a3);
		const float b0 = ex2(q[2] * scale - ms_hi), b1 = ex2(q[3] * scale - ms_hi), b2 = ex2(q[6] * scale - ms_hi), b3 = ex2(q[7] * scale - ms_hi);
		l_hi += b0; l_hi += b1; l_hi += b2; l_hi += b3;
		pf[2 * w + 1] = pack_e4m3x4(b0, b1, b2, b3);
	}
}
// 16 P values (4 column groups = 32 keys) -> the E4M3 A fragment of their P.V k-step (round to nearest, as FA3's
// convert_type_out), in the key order V^T is written in (transpose_v)
__device__ __forceinline__ void p_fragment(const float* q, uint32_t* pf) {
	pf[0] = pack_e4m3x4(q[0], q[1], q[4], q[5]);
	pf[1] = pack_e4m3x4(q[2], q[3], q[6], q[7]);
	pf[2] = pack_e4m3x4(q[8], q[9], q[12], q[13]);
	pf[3] = pack_e4m3x4(q[10], q[11], q[14], q[15]);
}
// a 64-key tile's 32 P values -> the fragments of its two k-steps (column groups 4 kk .. 4 kk + 3)
__device__ __forceinline__ void p_fragments(const float* pr, uint32_t* pa, uint32_t* pb) { p_fragment(pr, pa); p_fragment(pr + 16, pb); }
// V tile [64 keys][64 dims] (rows of `row_bytes`, chunk swizzle `sw`) -> V^T [dims][keys] in the A-fragment key order (64-B
// swizzled rows): warp role vmt handles keys 32 (vmt >> 1) .. + 31 and dims 32 (vmt & 1) .. + 31
template <int ROW_BYTES_, bool SW128>
__device__ __forceinline__ void transpose_v(const unsigned char* vs, int head, unsigned char* dst, int vmt, int lane) {
	const int kb = (vmt >> 1) * 32;
	const int vkey = kb + ((lane >> 3) << 3) + (lane & 7);
	const uint32_t vrow = smem_u32(vs + vkey * ROW_BYTES_);
	const int mj = lane >> 3, gr = lane & 7;
	const int cm = (mj >> 1) ? (kb >> 4) + 1 : (kb >> 4);
#pragma unroll
	for (int q = 0; q < 2; ++q) {
		const int pg = (vmt & 1) * 2 + q;
		uint32_t r0, r1, r2, r3;
		const uint32_t chunk = SW128 ? (((head << 2) + pg) ^ (vkey & 7)) : (pg ^ ((vkey >> 1) & 3));
		ldmatrix_x4_trans(r0, r1, r2, r3, vrow + (chunk << 4));
		const int rowm = 16 * pg + 2 * gr + (mj & 1);
		stmatrix_x4(smem_u32(dst + swz64(rowm, cm)), prmt(r0, r1, SEL_EVEN), prmt(r0, r1, SEL_ODD), prmt(r2, r3, SEL_EVEN), prmt(r2, r3, SEL_ODD));
	}
}
// q / k RMSNorm: the (exact) squares are added in the order of stock's Triton QK norm, whose layout follows its
// BLOCK_M (tree 0 / 1 / 2 for BLOCK_M 4 / 8 / 16): pair sums sq[2i] + sq[2i + 1], 1 / 2 / 4 adjacent pairs added in a lane,
// then a butterfly over the lanes (a level adds the element `stride` up); div.full by 64, + eps, rsqrt.approx.
__device__ __forceinline__ float qk_rstd(float ss) {
	asm("div.full.f32 %0, %0, 0f42800000;" : "+f"(ss));
	return rsqrtf(ss + RMS_EPS);
}
template <int TR>  // queries: lane t4 holds dims 4 t4 + 16 w + j = x[4 w + j], i.e. pairs 2 t4 + 8 w + e
__device__ __forceinline__ float qk_sum_q(const float* x) {
	float u[4][2];
#pragma unroll
	for (int i = 0; i < 8; ++i) u[i >> 1][i & 1] = x[2 * i] * x[2 * i] + x[2 * i + 1] * x[2 * i + 1];
#pragma unroll
	for (int e = 0; e < (TR ? 1 : 2); ++e) {
#pragma unroll
		for (int w = 0; w < 4; ++w) {
			if (TR) u[w][0] += u[w][1];
			if (TR == 2) u[w][0] += __shfl_xor_sync(FULLMASK, u[w][0], 1);
		}
		u[0][e] = (u[0][e] + u[2][e]) + (u[1][e] + u[3][e]);
		u[0][e] += __shfl_xor_sync(FULLMASK, u[0][e], 2);
		if (TR < 2) u[0][e] += __shfl_xor_sync(FULLMASK, u[0][e], 1);
	}
	return TR ? u[0][0] : u[0][0] + u[0][1];
}
template <int TR>  // new keys: lane lc holds dims 16 lc + i = v[i], i.e. pairs 8 lc + k
__device__ __forceinline__ float qk_sum_k(const float* v, unsigned mask) {
	float u[8];
#pragma unroll
	for (int k = 0; k < 8; ++k) u[k] = v[2 * k] * v[2 * k] + v[2 * k + 1] * v[2 * k + 1];
#pragma unroll
	for (int s = 1, n = 4; s <= TR; ++s, n >>= 1)  // adjacent pairs within the lane
#pragma unroll
		for (int k = 0; k < n; ++k) u[k] = u[2 * k] + u[2 * k + 1];
#pragma unroll
	for (int k = 0; k < (8 >> TR); ++k) {
		u[k] += __shfl_xor_sync(mask, u[k], 2);
		u[k] += __shfl_xor_sync(mask, u[k], 1);
	}
#pragma unroll
	for (int h = 4 >> TR; h >= 1; h >>= 1)
#pragma unroll
		for (int k = 0; k < h; ++k) u[k] += u[k + h];
	return u[0];
}
// query fragments (A of wgmma, E4M3) of rows (token tok, head g) for both tokens of the row pair: RMSNorm, BF16, optional
// RoPE from the cos / sin table [token][32 freq], BF16, E4M3. qw[r][w]: 4 dims (4 t4 + 16 w ..) of row r as bf16 words.
template <bool ROPE>
__device__ __forceinline__ void query_fragments(const uint2 (&qw)[2][4], const float* s_cos, const float* s_sin, int tok_lo, int tok_hi,
																								int t4, int tree, uint32_t (&qa)[2][4]) {
	float x[2][16];
#pragma unroll
	for (int r = 0; r < 2; ++r) {
#pragma unroll
		for (int w = 0; w < 4; ++w) {
			const __nv_bfloat162 p0 = *reinterpret_cast<const __nv_bfloat162*>(&qw[r][w].x), p1 = *reinterpret_cast<const __nv_bfloat162*>(&qw[r][w].y);
			x[r][w * 4 + 0] = __low2float(p0); x[r][w * 4 + 1] = __high2float(p0); x[r][w * 4 + 2] = __low2float(p1); x[r][w * 4 + 3] = __high2float(p1);
		}
		const float rn = qk_rstd(tree == 0 ? qk_sum_q<0>(x[r]) : tree == 1 ? qk_sum_q<1>(x[r]) : qk_sum_q<2>(x[r]));
#pragma unroll
		for (int i = 0; i < 16; ++i) x[r][i] = bf16_round(x[r][i] * rn);
		if (ROPE) {
			const int j = r ? tok_hi : tok_lo;
#pragma unroll
			for (int ks = 0; ks < 2; ++ks)
#pragma unroll
				for (int c = 0; c < 2; ++c) {  // dims ks * 32 + c * 16 + 4 t4 + {0, 1} / {2, 3}
					const int f = ks * 16 + c * 8 + 2 * t4;
					float* v = &x[r][ks * 8 + c * 4];
					const float c0 = s_cos[j * 32 + f], s0 = s_sin[j * 32 + f], c1 = s_cos[j * 32 + f + 1], s1 = s_sin[j * 32 + f + 1];
					const float e0 = v[0] * c0 - v[1] * s0, o0 = v[1] * c0 + v[0] * s0;
					const float e1 = v[2] * c1 - v[3] * s1, o1 = v[3] * c1 + v[2] * s1;
					v[0] = bf16_round(e0); v[1] = bf16_round(o0); v[2] = bf16_round(e1); v[3] = bf16_round(o1);
				}
		}
	}
#pragma unroll
	for (int ks = 0; ks < 2; ++ks) {
		qa[ks][0] = pack_e4m3x4(x[0][ks * 8 + 0], x[0][ks * 8 + 1], x[0][ks * 8 + 2], x[0][ks * 8 + 3]);
		qa[ks][1] = pack_e4m3x4(x[1][ks * 8 + 0], x[1][ks * 8 + 1], x[1][ks * 8 + 2], x[1][ks * 8 + 3]);
		qa[ks][2] = pack_e4m3x4(x[0][ks * 8 + 4], x[0][ks * 8 + 5], x[0][ks * 8 + 6], x[0][ks * 8 + 7]);
		qa[ks][3] = pack_e4m3x4(x[1][ks * 8 + 4], x[1][ks * 8 + 5], x[1][ks * 8 + 6], x[1][ks * 8 + 7]);
	}
}
// one new K row piece (16 dims of one head; 4 consecutive lanes hold a head): RMSNorm, BF16, RoPE (cos / sin of the dims'
// 8 frequency pairs), BF16. v holds 16 bf16-exact inputs on entry. `mask` covers the lanes calling this.
template <bool ROPE>
__device__ __forceinline__ void normalize_new_key(float* v, const float* cs, const float* sn, int tree, unsigned mask) {
	const float rn = qk_rstd(tree == 0 ? qk_sum_k<0>(v, mask) : tree == 1 ? qk_sum_k<1>(v, mask) : qk_sum_k<2>(v, mask));
#pragma unroll
	for (int q = 0; q < 16; ++q) v[q] = bf16_round(v[q] * rn);
	if (ROPE) {
#pragma unroll
		for (int q = 0; q < 8; ++q) {
			const float e = v[2 * q] * cs[q] - v[2 * q + 1] * sn[q], o = v[2 * q + 1] * cs[q] + v[2 * q] * sn[q];
			v[2 * q] = bf16_round(e); v[2 * q + 1] = bf16_round(o);
		}
	}
}

// Request schedule shared by the full-layer kernels. Request b owns `tiles[b]` = its cache tiles + one tile for the new
// tokens, laid out at offset `first[b]` of one virtual sequence; `VT` extra virtual tiles per request switch charge a
// range for the extra prologue and partial. The virtual sequence (length first[batch]) is cut into P_eff equal ranges,
// one per CTA, P_eff = min(grid, total) so every CTA has work.
template <int VT, int L>
__device__ __forceinline__ int build_schedule(const Params& p, int lane, int* s_first, int* s_tiles, int* s_seq) {
	const int seq = (lane < p.batch) ? max(p.cache_seqlens[lane] - L, 0) : 0;
	const int tb = (lane < p.batch) ? (seq + TILE - 1) / TILE + 1 : 0;
	int inc = tb;
#pragma unroll
	for (int o = 1; o < 32; o <<= 1) {
		const int v = __shfl_up_sync(FULLMASK, inc, o);
		if (lane >= o) inc += v;
	}
	if (lane < p.batch) { s_first[lane] = inc - tb + VT * lane; s_tiles[lane] = tb; s_seq[lane] = seq; }
	if (lane == 31) s_first[32] = inc + VT * (p.batch - 1);
	return inc;  // lane 31: all tiles
}
// Index of the last of `P` equal ranges of a `total`-tile sequence that starts at or before tile t
__device__ __forceinline__ int range_index(int t, int P, long long total) { return (int)((((long long)t + 1) * P + total - 1) / total) - 1; }

// One segment = the part of request b's tiles inside this CTA's range [lo, hi).
struct Segment {
	int b, k0, k1, ntc, nts;  // request, keys [k0, k1) of the cache, cache tiles, + the new-token tile if owned
	bool has_new;
};
// Advance to the next segment at virtual position `pos`; returns false when the range is done.
__device__ __forceinline__ bool next_segment(const int* s_first, const int* s_tiles, const int* s_seq, int batch, int hi, int& b,
																						 int& pos, Segment& sg) {
	if (pos >= hi) return false;
	while (b < batch - 1 && s_first[b] + s_tiles[b] <= pos) ++b;
	const int og = s_first[b], tg = s_tiles[b];
	if (og >= hi) return false;
	const int sa = max(pos, og) - og, se = min(hi, og + tg) - og;
	pos = og + se;
	sg.b = b;
	sg.has_new = (se == tg);
	sg.k0 = sa * TILE;
	sg.k1 = min(min(se, tg - 1) * TILE, s_seq[b]);
	sg.ntc = (sg.k1 > sg.k0) ? (sg.k1 - sg.k0 + TILE - 1) / TILE : 0;
	sg.nts = sg.ntc + (sg.has_new ? 1 : 0);
	return true;
}

// full_verify_kernel<L>: q_len L = 8 / 16, full-attention layers.
// One 640-thread CTA per SM. Warps 16-19 (producer warpgroup) stream the range's 64-key tiles (both kv heads, 128-B rows)
// into an 8-stage ring and prepare the new-token tile (L rows: normalised K and V in E4M3, also written to the cache).
// Threads 0-255 (half 0) and 256-511 (half 1) consume alternate ring positions (L = 16: every position, half h the tokens
// 8 h ..); in a half, warpgroup w handles kv head w: wgmma rows = (token, query head) pairs; a ring tile goes in two
// steps of 32 keys (16 FP32 score accumulators per thread, so the wgmma pipeline fits the register budget): Q.K^T into
// FP32 scores, the softmax (FP32 P and row sums, E4M3 P fragment), P.V. At a segment end (L = 8) half 1 hands its state to half 0,
// which stores the segment's partial (maximum, row sum and numerators, FP32) and counts it (L = 16: each half its rows);
// then every CTA takes merge tasks (16 / split output rows of one (request, kv head)) once all partials of that request
// are in.
constexpr int FV_STAGES = 8;
constexpr int FV_LIST_TILES = 16;  // producer: tiles per page-entry chunk staged in shared memory
constexpr int FV_VT = 12;  // virtual tiles per request switch
constexpr int FV_MERGE_BATCH = 12;  // partials per load round of a merge task
constexpr int FV_MERGE_MIN = 8;  // a row's partials are split over 4 or 16 threads while each gets at least this many
constexpr int FV_CONSUMER_REGS = 104, FV_PRODUCER_REGS = 56;
constexpr int FV_XCH_BYTES = 2 * 9 * 128 * 16;  // half 1 -> half 0 hand-over: [head][9][128 threads] float4
constexpr int FV_VT_ALL = 2 * 2 * 2 * VT_BYTES;  // V^T: [half][head][2 buffers]
constexpr int FV_SMEM = FV_STAGES * STAGE_BYTES + FV_VT_ALL + FV_XCH_BYTES + 2 * FV_LIST_TILES * TILE * 4 + 1024;
constexpr int FV_TILES_IN_FLIGHT = 5;  // the producer issues tile i once tile i - 5 has landed

template <int L>
__global__ void __launch_bounds__(640, 1) full_verify_kernel(const __grid_constant__ Params p) {
	constexpr int ROWS = 8 * L, S = FV_STAGES;
	constexpr bool WIDE = (L == 16);  // both halves take every tile, half hf the rows of tokens 8 hf .. 8 hf + 7
	extern __shared__ __align__(1024) unsigned char smem_raw[];
	unsigned char* const ring = smem_raw + (((smem_u32(smem_raw) + 1023u) & ~1023u) - smem_u32(smem_raw));
	unsigned char* const vtall = ring + S * STAGE_BYTES;
	unsigned char* const xch = vtall + FV_VT_ALL;
	int* const s_lst = reinterpret_cast<int*>(xch + FV_XCH_BYTES);
	__shared__ __align__(8) unsigned long long s_full[S], s_empty[S];
	__shared__ int s_first[33], s_tiles[32], s_seq[32], s_task[2], s_parts;
	__shared__ float4 s_merge_o[2][256];  // merge: per-half exchange of the partial-subset results
	__shared__ float2 s_merge_ml[2][256];
	const float scale = p.scale_log2;
	const int B = p.batch;
	if (threadIdx.x < 32) {
		const int b = threadIdx.x, inc = build_schedule<FV_VT, L>(p, b, s_first, s_tiles, s_seq);
		// the largest number of partials (ranges) any request is cut into
		const long long tot = __shfl_sync(FULLMASK, inc, 31) + FV_VT * (B - 1);
		const int Pn = (int)min((long long)gridDim.x, tot);
		int n = (b < B) ? range_index(s_first[b] + s_tiles[b] - 1, Pn, tot) - range_index(s_first[b], Pn, tot) + 1 : 0;
#pragma unroll
		for (int o = 16; o > 0; o >>= 1) n = max(n, __shfl_xor_sync(FULLMASK, n, o));
		if (b == 0) s_parts = n;
	}
	if (threadIdx.x == 32) {
		for (int s = 0; s < S; ++s) { mbar_init(smem_u32(&s_full[s]), 128); mbar_init(smem_u32(&s_empty[s]), WIDE ? 16 : 8); }
		asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
	}
	__syncthreads();
	const long long total = s_first[32];
	const int P = (int)min((long long)gridDim.x, total), pq = blockIdx.x;
	if (pq >= P) return;  // no range for this CTA (before any copy, barrier arrive or counter)
	const int lo = (int)(total * pq / P), hi = (int)(total * (pq + 1) / P);
	auto range_of = [&](int t) { return range_index(t, P, total); };  // last range starting at or before t

	if (threadIdx.x >= 512) {
		// ==== producer warpgroup: thread p copies chunk p & 7 of rows (p >> 3) + 16 j of K and V ====
		asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(FV_PRODUCER_REGS));
		const int pt = threadIdx.x - 512, ch = pt & 7, r0 = pt >> 3;
		const unsigned char* kc = p.k_cache + ch * 16;
		const unsigned char* vc = p.v_cache + ch * 16;
		uint32_t sow[4];
#pragma unroll
		for (int j = 0; j < 4; ++j) { const int r = r0 + 16 * j; sow[j] = (uint32_t)(r * 128 + ((ch ^ (r & 7)) << 4)); }
		const uint32_t ring_s = smem_u32(ring);
		auto pbar = [&]() { asm volatile("bar.sync 9, 128;" ::: "memory"); };
		uint32_t gt = 0;  // ring position of the segment's first tile
		int b = 0, pos = lo;
		Segment sg;
		while (next_segment(s_first, s_tiles, s_seq, B, hi, b, pos, sg)) {
			const int* pt_b = p.page_table + (size_t)sg.b * p.page_table_stride;
			const int kcl = max(sg.k1 - 1, 0);
			constexpr int CT = FV_LIST_TILES, CE = CT * TILE, EPT = CE / 128;
			int creg[EPT];
			// page entries go through a double-buffered shared list, a chunk of CT tiles at a time
			auto load_chunk = [&](int c) {
#pragma unroll
				for (int q = 0; q < EPT; ++q) creg[q] = __ldg(pt_b + min(sg.k0 + c * CE + q * 128 + pt, kcl));
			};
			auto store_chunk = [&](int c) {
				int* const ls = s_lst + (c & 1) * CE;
#pragma unroll
				for (int q = 0; q < EPT; ++q) ls[q * 128 + pt] = creg[q];
			};
			if (sg.ntc > 0) {
				load_chunk(0); pbar(); store_chunk(0); pbar();
				if (sg.ntc > CT) load_chunk(1);
			}
#pragma unroll 1
			for (int x = 0; x < sg.ntc; ++x) {
				const int c = x / CT, xl = x - c * CT;
				if (xl == 0 && x > 0) {
					store_chunk(c); pbar();
					if ((c + 1) * CT < sg.ntc) load_chunk(c + 1);
				}
				const uint32_t i = gt + (uint32_t)x, st = i % S;
				const int* const lr = s_lst + (c & 1) * CE + xl * TILE;
				unsigned rows[4];
#pragma unroll
				for (int j = 0; j < 4; ++j) rows[j] = (unsigned)lr[r0 + 16 * j];
				if (i >= (uint32_t)S) mbar_wait(smem_u32(&s_empty[st]), ((i / S) - 1) & 1);
				if (i >= (uint32_t)FV_TILES_IN_FLIGHT) {
					const uint32_t i2 = i - (uint32_t)FV_TILES_IN_FLIGHT;
					mbar_wait(smem_u32(&s_full[i2 % S]), (i2 / S) & 1);
				}
				const uint32_t kb = ring_s + st * STAGE_BYTES;
#pragma unroll
				for (int j = 0; j < 4; ++j) {
					const size_t o = (size_t)rows[j] * ROW_BYTES;
					cp16(kb + sow[j], kc + o);
					cp16(kb + TILE * 128 + sow[j], vc + o);
				}
				mbar_cp_arrive(smem_u32(&s_full[st]));
			}
			if (sg.has_new) {
				// the block's L tokens: thread pt -> (head pt >> 6, K/V (pt >> 5) & 1, tokens (pt >> 2) & 7 (+ 8), dims 16 (pt & 3) ..):
				// rows 0..L-1 of the tile and the cache; rows L..63 zero
				const uint32_t i = gt + (uint32_t)sg.ntc, st = i % S;
				if (i >= (uint32_t)S) mbar_wait(smem_u32(&s_empty[st]), ((i / S) - 1) & 1);
				unsigned char* const sb = ring + st * STAGE_BYTES;
#pragma unroll
				for (int j = 0; j < 4; ++j) {
					if (r0 + 16 * j >= L) {
						*reinterpret_cast<uint4*>(sb + sow[j]) = make_uint4(0u, 0u, 0u, 0u);
						*reinterpret_cast<uint4*>(sb + TILE * 128 + sow[j]) = make_uint4(0u, 0u, 0u, 0u);
					}
				}
#pragma unroll
				for (int t8 = 0; t8 < L; t8 += 8) {
					const int hh = pt >> 6, is_v = (pt >> 5) & 1, jj = t8 + ((pt >> 2) & 7), lc = pt & 3;
					const size_t tok = (size_t)sg.b * L + jj;
					const __nv_bfloat16* src = p.qkv + tok * p.qkv_stride + (HQ + (is_v ? HKV : 0) + hh) * D + lc * 16;
					float v[16];
					unpack_bf16x16(*reinterpret_cast<const uint4*>(src), *reinterpret_cast<const uint4*>(src + 8), v);
					if (!is_v) normalize_new_key<false>(v, nullptr, nullptr, p.qk_tree, FULLMASK);  // (the 4 lanes of a K row share the warp)
					const uint4 q4 = pack_e4m3x16(v);
					*reinterpret_cast<uint4*>(sb + (is_v ? TILE * 128 : 0) + swz128(jj, hh * 4 + lc)) = q4;
					*reinterpret_cast<uint4*>((is_v ? p.v_cache : p.k_cache) + (size_t)p.cache_loc[tok] * ROW_BYTES + hh * D + lc * 16) = q4;
				}
				mbar_arrive(smem_u32(&s_full[st]));
			}
			gt += (uint32_t)sg.nts;
		}
		asm volatile("cp.async.wait_all;" ::: "memory");
		return;
	}

	// ==== consumers: half hf takes the ring positions of parity hf, warpgroup wg = kv head ====
	asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(FV_CONSUMER_REGS));
	const int hf = threadIdx.x >> 8;
	const int tid = threadIdx.x & 255, wg = tid >> 7, wt = tid & 127, warp = wt >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
	const int kvh = wg;
	auto hbar = [&]() { asm volatile("bar.sync %0, 256;" : : "r"(1 + hf) : "memory"); };  // the 256 threads of this half
	const int wgb = 5 + hf * 2 + wg;  // this warpgroup's named barrier
	unsigned char* const vtb = vtall + (hf * 2 + wg) * 2 * VT_BYTES;  // this warpgroup's 2 V^T buffers
	const int mt = warp, tok_lo = 2 * mt + (WIDE ? 8 * hf : 0), tok_hi = tok_lo + 1;
	const uint64_t dq0 = make_desc_sw128(smem_u32(ring + kvh * 64)), dv0 = make_desc_sw64(smem_u32(vtb));
	// V(stage) of head kvh -> V^T[buf]: this thread's ldmatrix / stmatrix addresses for stage 0, buffer 0
	uint32_t vt_ld, vt_st;
	{
		const int kb = (mt >> 1) * 32, vkey = kb + lane, pg0 = (mt & 1) * 2;
		const int mj = lane >> 3, gr = lane & 7, cm = (mj >> 1) ? (kb >> 4) + 1 : (kb >> 4);
		vt_ld = smem_u32(ring + TILE * 128 + vkey * 128) + (uint32_t)((((kvh << 2) + pg0) ^ (vkey & 7)) << 4);
		vt_st = smem_u32(vtb + swz64(16 * pg0 + 2 * gr + (mj & 1), cm));
	}
	auto transpose_stage = [&](uint32_t ld0, uint32_t st0, uint32_t stage, int buf) {
		const uint32_t la = ld0 + stage * (uint32_t)STAGE_BYTES, sa = st0 + (uint32_t)buf * (uint32_t)VT_BYTES;
		uint32_t r0, r1, r2, r3, u0, u1, u2, u3;
		ldmatrix_x4_trans(r0, r1, r2, r3, la);
		ldmatrix_x4_trans(u0, u1, u2, u3, la ^ 16u);
		stmatrix_x4(sa, prmt(r0, r1, SEL_EVEN), prmt(r0, r1, SEL_ODD), prmt(r2, r3, SEL_EVEN), prmt(r2, r3, SEL_ODD));
		stmatrix_x4(sa + 1024u, prmt(u0, u1, SEL_EVEN), prmt(u0, u1, SEL_ODD), prmt(u2, u3, SEL_EVEN), prmt(u2, u3, SEL_ODD));
	};
	uint32_t gt = 0;
	int vb = 0;  // this warpgroup's next V^T buffer
	int b = 0, pos = lo, nseg = 0;
	Segment sg;
	while (next_segment(s_first, s_tiles, s_seq, B, hi, b, pos, sg)) {
		const int gi = sg.b * HKV + kvh;
		const int slot = kvh * (P + B) + pq + sg.b;
		uint32_t qa[2][4];
		{
			uint2 qw[2][4];
#pragma unroll
			for (int r = 0; r < 2; ++r) {
				const __nv_bfloat16* q = p.qkv + (size_t)(sg.b * L + (r ? tok_hi : tok_lo)) * p.qkv_stride + (kvh * 8 + g) * D + 4 * t4;
#pragma unroll
				for (int w = 0; w < 4; ++w) qw[r][w] = *reinterpret_cast<const uint2*>(q + 16 * w);
			}
			query_fragments<false>(qw, nullptr, nullptr, tok_lo, tok_hi, t4, p.qk_tree, qa);
		}
		// softmax state of this thread's row pair: running maxima of the raw scores, row sums (this thread's columns; the
		// 4 threads of a row add up at the segment end, as in FA3) and the P.V accumulators [8 column groups][lo, lo, hi, hi]
		float mx_lo = NEG_INF, mx_hi = NEG_INF, l_lo = 0.f, l_hi = 0.f;
		float accw[8][4];
#pragma unroll
		for (int j = 0; j < 8; ++j) { accw[j][0] = accw[j][1] = accw[j][2] = accw[j][3] = 0.f; }
		uint32_t pf[4] = {0u, 0u, 0u, 0u};
		float sch[16];
		// loop-invariant addresses kept in registers (the `z` adds below stop the compiler from re-deriving them every tile)
		uint32_t full0 = smem_u32(&s_full[0]), empty0 = smem_u32(&s_empty[0]), ld = vt_ld, stv = vt_st;
		uint32_t dq_lo = (uint32_t)dq0, dv_lo = (uint32_t)dv0, l0 = (lane == 0) ? 1u : 0u, wgbr = (uint32_t)wgb;
		const uint32_t dq_hi = (uint32_t)(dq0 >> 32), dv_hi = (uint32_t)(dv0 >> 32);
		bool acquired = false;  // this tile was acquired and proxy-fenced in the previous iteration
#pragma unroll 1
		for (int x = (WIDE || (gt & 1u) == (uint32_t)hf) ? 0 : 1; x < sg.nts; x += WIDE ? 1 : 2) {
			const uint32_t i = gt + (uint32_t)x, st = i % S;
			{
				const uint32_t z = (uint32_t)x >> 30;
				full0 += z; empty0 += z; ld += z; stv += z;
			}
			bool next_ok = false;
			if (!acquired) {
				mbar_wait(full0 + 8u * st, (i / S) & 1);
				fence_proxy_async();  // the tile's cp.async / generic writes -> this thread's wgmma reads
			}
			const bool is_new = (x == sg.ntc), edge = is_new || x == sg.ntc - 1;
			const int tbase = sg.k0 + x * TILE;
#pragma unroll
			for (int h = 0; h < 2; ++h) {  // keys 32 h .. 32 h + 31 of the tile: one online-softmax step
				{
					FENCE_ACC16(sch);
					wg_fence();
					const uint64_t d = ((uint64_t)dq_hi << 32) | (dq_lo + st * (uint32_t)(STAGE_BYTES >> 4) + (uint32_t)h * (uint32_t)((32 * 128) >> 4));
					wgmma_64x32x32_e4m3(sch, qa[0], d, 0);
					wgmma_64x32x32_e4m3(sch, qa[1], d + 2, 1);
					wg_commit();
				}
				if (h == 0) transpose_stage(ld, stv, st, vb);
				wg_wait<0>();  // Q.K^T of these keys
				FENCE_ACC16(sch);
				if (h == 1) {
					__syncwarp();
					if (l0) mbar_arrive(empty0 + 8u * st);  // K (wgmma) and V (transpose) of the stage are consumed
					// look ahead: has this half's next tile landed? (then the next iteration skips its wait and fence)
					if (x + (WIDE ? 1 : 2) < sg.nts) { const uint32_t i2 = i + (WIDE ? 1u : 2u); next_ok = mbar_test(full0 + 8u * (i2 % S), (i2 / S) & 1); }
				}
				if (edge) {  // mask keys past the cache / the causal block
#pragma unroll
					for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
						for (int e = 0; e < 2; ++e) {
							const int kl = (4 * h + nt) * 8 + 2 * t4 + e;
							bool vlo, vhi;
							if (is_new) { vlo = (kl < L) && (kl <= tok_lo); vhi = (kl < L) && (kl <= tok_hi); }
							else { vlo = vhi = (tbase + kl < sg.k1); }
							if (!vlo) sch[4 * nt + e] = NEG_INF;
							if (!vhi) sch[4 * nt + 2 + e] = NEG_INF;
						}
					}
				}
				{
					float tm_lo = NEG_INF, tm_hi = NEG_INF;
					thread_max(sch, 16, tm_lo, tm_hi);
					raise_max<true>(tm_lo, tm_hi, scale, mx_lo, mx_hi, l_lo, l_hi, &accw[0][0]);
					scores_to_fragment(sch, scale, mx_lo, mx_hi, l_lo, l_hi, pf);
				}
				if (h == 0) {
					fence_proxy_async();
					asm volatile("bar.sync %0, 128;" :: "r"(wgbr) : "memory");  // the warpgroup's V^T is complete
				}
				{
					const uint64_t vd = ((uint64_t)dv_hi << 32) | (dv_lo + (uint32_t)vb * (uint32_t)(VT_BYTES >> 4) + 2u * (uint32_t)h);
					float* accp = &accw[0][0];
					FENCE_ACC32(accp);
					wg_fence();
					wgmma_64x64x32_e4m3(accp, pf, vd, 1);
					wg_commit();
					// The P.V is done before the next Q.K^T is issued: ptxas puts the P fragment into this step's dead score
					// registers, and serialises every wgmma of the kernel if the next Q.K^T writes them while the P.V reads them.
					wg_wait<0>();
					FENCE_ACC32(accp);
					asm volatile("" : : "r"(pf[0]), "r"(pf[1]), "r"(pf[2]), "r"(pf[3]) : "memory");
				}
			}
			acquired = __all_sync(FULLMASK, next_ok);
			vb ^= 1;
		}
		gt += (uint32_t)sg.nts;
		// ---- segment end: half 1 hands its state to half 0, which writes the partial and counts it
		// the row sums of the 4 threads of a row (FA3's finalize)
		l_lo += __shfl_xor_sync(FULLMASK, l_lo, 2); l_lo += __shfl_xor_sync(FULLMASK, l_lo, 1);
		l_hi += __shfl_xor_sync(FULLMASK, l_hi, 2); l_hi += __shfl_xor_sync(FULLMASK, l_hi, 1);
		float4* const xb = reinterpret_cast<float4*>(xch) + wg * 9 * 128 + wt;
		const bool last_seg = (pos >= hi) || (b + 1 < B && s_first[b + 1] >= hi);
		if (WIDE) {  // each half writes the partial of its own rows
			float* pml = p.part_ml + (size_t)slot * ROWS * 2;
			float* po = p.part_o + (size_t)slot * ROWS * 64;
			const int row_lo = tok_lo * 8 + g, row_hi = tok_hi * 8 + g;
			if (t4 == 0) {
				pml[row_lo * 2] = mx_lo; pml[row_lo * 2 + 1] = l_lo;
				pml[row_hi * 2] = mx_hi; pml[row_hi * 2 + 1] = l_hi;
			}
#pragma unroll
			for (int m = 0; m < 4; ++m) {
				const int j = 2 * m, d0 = 16 * m + 4 * t4;
				*reinterpret_cast<float4*>(po + row_lo * 64 + d0) = make_float4(accw[j][0], accw[j][1], accw[j + 1][0], accw[j + 1][1]);
				*reinterpret_cast<float4*>(po + row_hi * 64 + d0) = make_float4(accw[j][2], accw[j][3], accw[j + 1][2], accw[j + 1][3]);
			}
		} else if (hf == 1) {
			if (nseg > 0) asm volatile("bar.sync 4, 512;" ::: "memory");  // half 0 has read the previous hand-over
			xb[0] = make_float4(mx_lo, mx_hi, l_lo, l_hi);
#pragma unroll
			for (int j = 0; j < 8; ++j) xb[(1 + j) * 128] = make_float4(accw[j][0], accw[j][1], accw[j][2], accw[j][3]);
			asm volatile("bar.arrive 3, 512;" ::: "memory");
		} else {
			asm volatile("bar.sync 3, 512;" ::: "memory");
			const float4 h1 = xb[0];
			float4 o1[8];
#pragma unroll
			for (int j = 0; j < 8; ++j) o1[j] = xb[(1 + j) * 128];
			if (!last_seg) asm volatile("bar.arrive 4, 512;" ::: "memory");
			// the two halves' states join like two tiles of one online softmax: both rescale to the common maximum
			const float m_lo = fmaxf(mx_lo, h1.x), m_hi = fmaxf(mx_hi, h1.y);
			const float a0l = max_scale(mx_lo, m_lo, scale), a1l = max_scale(h1.x, m_lo, scale);
			const float a0h = max_scale(mx_hi, m_hi, scale), a1h = max_scale(h1.y, m_hi, scale);
			float* pml = p.part_ml + (size_t)slot * ROWS * 2;
			float* po = p.part_o + (size_t)slot * ROWS * 64;
			const int row_lo = tok_lo * 8 + g, row_hi = tok_hi * 8 + g;
			if (t4 == 0) {
				pml[row_lo * 2] = m_lo; pml[row_lo * 2 + 1] = a0l * l_lo + a1l * h1.z;
				pml[row_hi * 2] = m_hi; pml[row_hi * 2 + 1] = a0h * l_hi + a1h * h1.w;
			}
			// FP32 numerators; dims 16 m + 4 t4 .. hold accumulator columns 8 j + 2 t4 (+1) of j = 2m, 2m+1 (permuted back in
			// the merge)
#pragma unroll
			for (int m = 0; m < 4; ++m) {
				const int j = 2 * m, d0 = 16 * m + 4 * t4;
				*reinterpret_cast<float4*>(po + row_lo * 64 + d0) =
						make_float4(a0l * accw[j][0] + a1l * o1[j].x, a0l * accw[j][1] + a1l * o1[j].y,
												a0l * accw[j + 1][0] + a1l * o1[j + 1].x, a0l * accw[j + 1][1] + a1l * o1[j + 1].y);
				*reinterpret_cast<float4*>(po + row_hi * 64 + d0) =
						make_float4(a0h * accw[j][2] + a1h * o1[j].z, a0h * accw[j][3] + a1h * o1[j].w,
												a0h * accw[j + 1][2] + a1h * o1[j + 1].z, a0h * accw[j + 1][3] + a1h * o1[j + 1].w);
			}
		}
		hbar();
		if ((WIDE || hf == 0) && wt == 0) atom_add_acq_rel(p.counters + 32 * gi, 1);  // releases the half's partial stores (ordered by hbar)
		++nseg;
	}
	// ---- merge tasks: (request, kv head, 16 / SPLIT rows). Thread = (row, partial subset sub, dims 4 (tid & 15) ..): the
	// SPLIT threads of a (row, dims) merge every SPLIT-th partial and combine in shared memory. A request cut into many
	// partials has a long merge, so the rows' partials are split 4 or 16 ways while each thread keeps FV_MERGE_MIN of them.
	// A partial weighs exp2((its maximum - the common maximum) * scale), the rescale of the online softmax.
	{
		const int G = B * HKV;
		const int parts = s_parts;
		const int split = (parts >= 16 * FV_MERGE_MIN) ? 16 : (parts >= 4 * FV_MERGE_MIN) ? 4 : 1, tasks_per_head = (ROWS / 16) * split, ntask = G * tasks_per_head;
		int* const task_ctr = p.counters + 32 * G;
		int* const done_ctr = p.counters + 32 * G + 32;
		const int grp = tid >> 4, row = grp / split, sub = grp - row * split, dq = 4 * (tid & 15);
		float4* const x_o = s_merge_o[hf];
		float2* const x_ml = s_merge_ml[hf];
		while (true) {
			if (tid == 0) s_task[hf] = atomicAdd(task_ctr, 1);
			hbar();
			const int k = s_task[hf];
			hbar();
			if (k >= ntask) break;
			const int gq = k / tasks_per_head, rr = (k - gq * tasks_per_head) * (16 / split) + row, bq = gq >> 1, hq_ = gq & 1;
			const int q0 = range_of(s_first[bq]), ns = range_of(s_first[bq] + s_tiles[bq] - 1) - q0 + 1;
			const int first = hq_ * (P + B) + q0 + bq;
			const int hq = hq_ * 8 + (rr & 7);
			const size_t tok = (size_t)bq * L + (rr >> 3);
			const uint2 gw = *reinterpret_cast<const uint2*>(p.qkv + tok * p.qkv_stride + (HQ + 2 * HKV) * D + hq * D + dq);
			if (tid == 0) {  // every partial of (request, head) is in
				while (ld_acquire(p.counters + 32 * gq) < (WIDE ? 2 * ns : ns)) __nanosleep(32);
			}
			hbar();
			const float* ml = p.part_ml + (size_t)first * ROWS * 2 + rr * 2;
			const float* oo = p.part_o + (size_t)first * ROWS * 64 + rr * 64 + dq;
			float M = NEG_INF, Ls = 0.f;
			float4 O = make_float4(0.f, 0.f, 0.f, 0.f);
			for (int s0 = sub; s0 < ns; s0 += split * FV_MERGE_BATCH) {
				// all loads of the batch go out before any is used (indices clamped, extra entries weighted 0)
				float2 mlv[FV_MERGE_BATCH];
				float4 ow[FV_MERGE_BATCH];
#pragma unroll
				for (int j = 0; j < FV_MERGE_BATCH; ++j) {
					const size_t s = (size_t)min(s0 + j * split, ns - 1);
					mlv[j] = __ldcg(reinterpret_cast<const float2*>(ml + s * ROWS * 2));
					ow[j] = __ldcg(reinterpret_cast<const float4*>(oo + s * ROWS * 64));
				}
#pragma unroll
				for (int j = 0; j < FV_MERGE_BATCH; ++j)
					if (s0 + j * split >= ns) mlv[j].x = NEG_INF;
				float mx = M;
#pragma unroll
				for (int j = 0; j < FV_MERGE_BATCH; ++j) mx = fmaxf(mx, mlv[j].x);
				const float a = max_scale(M, mx, scale);
				Ls *= a; O.x *= a; O.y *= a; O.z *= a; O.w *= a;
#pragma unroll
				for (int j = 0; j < FV_MERGE_BATCH; ++j) {
					const float w = max_scale(mlv[j].x, mx, scale);
					const float4 ov = ow[j];
					Ls += w * mlv[j].y;
					O.x += w * ov.x; O.y += w * ov.y; O.z += w * ov.z; O.w += w * ov.w;
				}
				M = mx;
			}
			if (split > 1) {  // combine the row's subsets (every thread of the row computes the same result)
				x_o[tid] = O;
				x_ml[tid] = make_float2(M, Ls);
				hbar();
				const int base = (grp - sub) * 16 + (tid & 15);
				float mx = NEG_INF;
				for (int j = 0; j < split; ++j) mx = fmaxf(mx, x_ml[base + 16 * j].x);
				O = make_float4(0.f, 0.f, 0.f, 0.f);
				Ls = 0.f;
				for (int j = 0; j < split; ++j) {
					const float2 mj = x_ml[base + 16 * j];
					const float w = max_scale(mj.x, mx, scale);
					const float4 oj = x_o[base + 16 * j];
					Ls += w * mj.y;
					O.x += w * oj.x; O.y += w * oj.y; O.z += w * oj.z; O.w += w * oj.w;
				}
			}
			{  // undo the partial layout's permutation: this thread then holds dims dq .. dq + 3
				const bool odd = (lane & 1) != 0;
				const float sx = odd ? O.x : O.z, sy = odd ? O.y : O.w;
				const float rx = __shfl_xor_sync(FULLMASK, sx, 1), ry = __shfl_xor_sync(FULLMASK, sy, 1);
				if (odd) { O.x = rx; O.y = ry; } else { O.z = rx; O.w = ry; }
				const int peer = (lane & ~3) | ((lane & 1) << 1) | ((lane & 2) >> 1);
				O.x = __shfl_sync(FULLMASK, O.x, peer); O.y = __shfl_sync(FULLMASK, O.y, peer);
				O.z = __shfl_sync(FULLMASK, O.z, peer); O.w = __shfl_sync(FULLMASK, O.w, peer);
			}
			store_gated_row4(O, Ls, gw, p.norm_v16, p.out + tok * (HQ * D) + hq * D + dq, sub == 0);
		}
		if (tid == 0 && atomicAdd(done_ctr, 1) == 2 * P - 1) {  // the last half out zeroes the counters for the next launch
			for (int i = 0; i < G; ++i) p.counters[32 * i] = 0;
			*task_ctr = 0;
			*done_ctr = 0;
		}
	}
}

__device__ __forceinline__ void mbar_wait_once(uint32_t a) { while (!mbar_test(a, 0u)) { } }  // single-use barriers: parity 0

// sliding_verify_kernel<NSR, L>: q_len L = 8 / 16, sliding-window layers. One cluster of NSR CTAs (2, 3 or 8) per (request, kv
// head, group of 8 tokens); rank r holds window keys [start + KPC r, + KPC) as 64-B rows of this head, all copies in flight at
// once, plus (last rank) the L new tokens as a 32-row block. 4 warpgroups x KPC / 4 keys: wgmma rows = (token, query head) as in full_verify_kernel; each
// warpgroup takes its 64-key tiles in order, one online-softmax step per tile (the copies of tiles 0, 1
// go out first, those of tiles 2, 3 after the prologue); the new block (L keys, masked except in the last rank's last
// warpgroup) goes with the last tile. Warp q of a warpgroup copies, fences and transposes tile q, so a step waits only for
// its own tile. The steps are unrolled and no wgmma sits under a run-time branch (ptxas would serialise the pipeline).
// The warpgroups' partials (FP32) combine in smem; each output row is owned by one rank, which receives the other ranks'
// combined rows (FP32) over DSMEM and finishes it.
template <int NSR>
struct SlidingVerifyCfg {
	static constexpr int KPC = (NSR == 3) ? 768 : 2048 / NSR;  // window keys per CTA (NSR x KPC >= 2047)
	static constexpr int ROWS = KPC + 32;  // + the new-token block
	static constexpr int ORW = (NSR == 3) ? 22 : 64 / NSR;  // output rows owned per rank
	static constexpr int KPW = KPC / 4;  // keys per warpgroup
	static constexpr int TPW = KPW / 64;  // tiles per warpgroup (1 .. 4)
	static constexpr int SMEM = 2 * ROWS * H_ROWB + 4 * 3 * VT_BYTES + 1024;
};

template <int NSR, int L>
__global__ void __launch_bounds__(512, 1) sliding_verify_kernel(const __grid_constant__ Params p) {
	namespace cg = cooperative_groups;
	using C = SlidingVerifyCfg<NSR>;
	constexpr int KPC = C::KPC, ORW = C::ORW, KPW = C::KPW, TPW = C::TPW, NWG = 4, NB = L / 2;  // NB: new-block scores per thread
	static_assert(NWG * 64 * 68 * 4 <= 2 * C::ROWS * H_ROWB + 4 * 3 * VT_BYTES, "the warpgroup partials fit over K / V / V^T");
	extern __shared__ __align__(1024) unsigned char smem_raw[];
	unsigned char* smem = smem_raw + (((smem_u32(smem_raw) + 1023u) & ~1023u) - smem_u32(smem_raw));
	unsigned char* kt = smem;  // K rows [KPC + 32][64 B] (sw64); rows KPC..: the new tokens
	unsigned char* vt = smem + C::ROWS * H_ROWB;  // V rows
	unsigned char* vtall = smem + 2 * C::ROWS * H_ROWB;  // V^T [4 wg][3][64 rows][64 B]: even tiles, odd tiles, the new block
	float* comb = reinterpret_cast<float*>(smem);  // after the loop: [4 wg][64 rows][68] (numerators [64], maximum, row sum)
	__shared__ float s_cos[L * 32], s_sin[L * 32];  // RoPE of token j, frequency f: [j * 32 + f]
	__shared__ __align__(16) float s_rcv[(NSR - 1) * ORW * 64];  // the other ranks' combined rows of this owner
	__shared__ __align__(16) float s_rcvml[(NSR - 1) * ORW * 2];  // (m, l) of those rows
	__shared__ __align__(8) unsigned long long s_rbar;
	__shared__ __align__(16) unsigned char s_gate[64 * 128];  // this rank's gate rows (row = token * 8 + head)
	__shared__ __align__(16) uint32_t s_qa[4 * 2 * 32 * 4];  // E4M3 query fragments [mt][ks][lane][4]
	const uint32_t rbar = smem_u32(&s_rbar);
	cg::cluster_group cl = cg::this_cluster();
	const int rank = (int)cl.block_rank();
	// cluster = (request b, kv head, token group): the rows of tokens tok0 .. tok0 + 7 (a 16-token block takes two clusters)
	const int cid = blockIdx.x / NSR, b = cid / (HKV * L / 8), kvh = (cid / (L / 8)) % HKV, tok0 = 8 * (cid % (L / 8));
	const int tid = threadIdx.x, wg = tid >> 7, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
	const int mt = warp & 3, tok_lo = tok0 + 2 * mt, tok_hi = tok_lo + 1;  // block tokens of this warp's row pair
	const bool newtok = (rank == NSR - 1) && (wg == NWG - 1);  // this warpgroup's mini tile holds the L new keys
	// warp `tq` of the warpgroup (rotated by wg) copies tile tq of the warpgroup's keys; the warps of tiles 0, 1 are "early",
	// those of tiles 2, 3 "late". The late warps also do the one-time prologue: RoPE table, query fragments, gate rows.
	const int tq = ((warp & 3) + wg) & 3;
	const bool has_tile = 64 * tq < KPW;
	const bool late = tq >= 2;
	const int u = (wg * 2 + (tq & 1)) * 32 + lane;  // a late thread's index 0..255
	const int seq = max(p.cache_seqlens[b] - L, 0);
	const int window = p.window;
	// 0. loads that do not need the sequence length
	uint2 lq[4] = {make_uint2(0u, 0u), make_uint2(0u, 0u), make_uint2(0u, 0u), make_uint2(0u, 0u)};  // a late thread's query words
	uint4 lgate = make_uint4(0u, 0u, 0u, 0u);  // and 16 B of an own gate row
	const int grow_i = u >> 3;
	const int grow = (NSR == 2) ? (32 * rank + grow_i) : ((grow_i < ORW && ORW * rank + grow_i < 64) ? ORW * rank + grow_i : -1);
	float rope_cos[L / 8], rope_sin[L / 8];  // a late thread's RoPE table entries u + 256 e: token (u >> 5) + 8 e, frequency u & 31
	if (late) {
#pragma unroll
		for (int e = 0; e < L / 8; ++e) {
			const float* cs = p.cos_sin + (size_t)p.positions[b * L + (u >> 5) + 8 * e] * D;
			rope_cos[e] = cs[u & 31];
			rope_sin[e] = cs[32 + (u & 31)];
		}
		const int jt = tok0 + 2 * wg + (tq & 1);  // late warp (wg, tq) preps the rows of token jt
		const __nv_bfloat16* q = p.qkv + (size_t)(b * L + jt) * p.qkv_stride + (kvh * 8 + g) * D + 4 * t4;
#pragma unroll
		for (int w = 0; w < 4; ++w) lq[w] = *reinterpret_cast<const uint2*>(q + 16 * w);
		if (grow >= 0)
			lgate = *reinterpret_cast<const uint4*>(p.qkv + (size_t)(b * L + tok0 + (grow >> 3)) * p.qkv_stride + (HQ + 2 * HKV) * D +
																							(kvh * 8 + (grow & 7)) * D + (u & 7) * 8);
	}
	// the new tokens: the last rank's late warps 15 (and 12 when L = 16), lane -> token (lane >> 2) + 8 (warp == 12), dims
	// (lane & 3) * 16 .. (late warps: they read the RoPE table after the late warps' barrier)
	const int njj = (lane >> 2) + ((warp == 12) ? 8 : 0), nlc = lane & 3;
	const bool nprep = (rank == NSR - 1) && (warp == 15 || (L == 16 && warp == 12));
	uint4 nk0 = make_uint4(0u, 0u, 0u, 0u), nk1 = nk0, nv0 = nk0, nv1 = nk0;
	int64_t nloc = 0;
	if (nprep) {
		const __nv_bfloat16* srck = p.qkv + (size_t)(b * L + njj) * p.qkv_stride + (HQ + kvh) * D + nlc * 16;
		const __nv_bfloat16* srcv = srck + HKV * D;
		nk0 = *reinterpret_cast<const uint4*>(srck); nk1 = *reinterpret_cast<const uint4*>(srck + 8);
		nv0 = *reinterpret_cast<const uint4*>(srcv); nv1 = *reinterpret_cast<const uint4*>(srcv + 8);
		nloc = p.cache_loc[b * L + njj];
	}
	const float scale = p.scale_log2;
	if (tid == 0) {
		mbar_init(rbar, 1);
		const uint32_t rows_in = (NSR - 1) * ((NSR == 3) ? min(ORW, 64 - ORW * rank) : ORW);
		asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(rbar), "r"(rows_in * (64 * 4 + 2 * 4)) : "memory");
		asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
	}
	asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
	// 1. this rank's cached keys [k0, k1): warp tq copies keys wg * KPW + 64 tq + (lane >> 2) + 8 e, chunk lane & 3
	const int start = max(seq - window + 1, 0);
	const int k0 = start + rank * KPC, k1 = min(k0 + KPC, seq);
	const int key0 = wg * KPW + 64 * tq + (lane >> 2);
	int rows[8];
#pragma unroll
	for (int e = 0; e < 8; ++e) {
		const int pkey = k0 + key0 + 8 * e;
		rows[e] = (pkey < k1 && has_tile) ? __ldg(p.page_table + (size_t)b * p.page_table_stride + pkey) : 0;
	}
	if (late) {
#pragma unroll
		for (int e = 0; e < L / 8; ++e) { s_cos[u + 256 * e] = rope_cos[e]; s_sin[u + 256 * e] = rope_sin[e]; }
	}
	const int cchunk = lane & 3;
	const unsigned char* const ckc = p.k_cache + kvh * 64 + cchunk * 16;
	const unsigned char* const cvc = p.v_cache + kvh * 64 + cchunk * 16;
	auto issue_tile = [&](bool keys, bool values) {  // this warp's tile (zero-filled past k1), one cp.async group
		const uint32_t sw0 = (uint32_t)swz64(key0, cchunk), dk0 = smem_u32(kt) + sw0, dv0 = smem_u32(vt) + sw0;
#pragma unroll
		for (int e = 0; e < 8; ++e) {
			const int bytes = (k0 + key0 + 8 * e < k1) ? 16 : 0;
			if (keys) cp16_zfill(dk0 + 512u * e, ckc + (size_t)(unsigned)rows[e] * ROW_BYTES, bytes);
			if (values) cp16_zfill(dv0 + 512u * e, cvc + (size_t)(unsigned)rows[e] * ROW_BYTES, bytes);
		}
		cp_commit();
	};
	if (!late && has_tile) issue_tile(true, true);  // tiles 0, 1 at once
	unsigned char* const vtb = vtall + wg * 3 * VT_BYTES;  // this warpgroup's V^T buffers
	if (late) {
		asm volatile("bar.sync 13, 256;" ::: "memory");  // the late warps' RoPE table entries
		const int rr = tq & 1, jt = tok0 + 2 * wg + rr;
		uint2 qw[2][4];
#pragma unroll
		for (int w = 0; w < 4; ++w) qw[0][w] = qw[1][w] = lq[w];
		uint32_t qa[2][4];
		query_fragments<true>(qw, s_cos, s_sin, jt, jt, t4, p.qk_tree, qa);
#pragma unroll
		for (int ks = 0; ks < 2; ++ks) {  // rows of token jt sit in the lo (rr 0) or hi (rr 1) half of mt = wg's fragments
			uint32_t* dq = s_qa + ((wg * 2 + ks) * 32 + lane) * 4;
			dq[rr] = qa[ks][0];
			dq[2 + rr] = qa[ks][2];
		}
		if (grow >= 0) *reinterpret_cast<uint4*>(s_gate + grow * 128 + (u & 7) * 16) = lgate;
	}
	// 2. the new block (rows KPC .. KPC + 31): the last rank's last warps prep the L tokens (the cache gets this cluster's
	// token group); zeros elsewhere
	if (nprep) {
		float v[16];
		unpack_bf16x16(nk0, nk1, v);
		normalize_new_key<true>(v, &s_cos[njj * 32 + nlc * 8], &s_sin[njj * 32 + nlc * 8], p.qk_tree, FULLMASK);
		const uint4 k4 = pack_e4m3x16(v);
		unpack_bf16x16(nv0, nv1, v);
		const uint4 v4 = pack_e4m3x16(v);
		*reinterpret_cast<uint4*>(kt + swz64(KPC + njj, nlc)) = k4;
		*reinterpret_cast<uint4*>(vt + swz64(KPC + njj, nlc)) = v4;
		if ((njj & ~7) == tok0) {
			*reinterpret_cast<uint4*>(p.k_cache + (size_t)nloc * ROW_BYTES + kvh * D + nlc * 16) = k4;
			*reinterpret_cast<uint4*>(p.v_cache + (size_t)nloc * ROW_BYTES + kvh * D + nlc * 16) = v4;
		}
	} else if (tid < (rank == NSR - 1 ? 128 - 4 * L : 128)) {  // zero rows: the last rank's KPC + L .., the others' KPC ..
		const int i = (rank == NSR - 1) ? (4 * L + tid) : tid;
		const int row = KPC + (i >> 2), chk = i & 3;
		*reinterpret_cast<uint4*>(kt + swz64(row, chk)) = make_uint4(0u, 0u, 0u, 0u);
		*reinterpret_cast<uint4*>(vt + swz64(row, chk)) = make_uint4(0u, 0u, 0u, 0u);
	}
	__syncthreads();  // the query fragments, gate rows and the new block
	uint32_t qa[2][4];
#pragma unroll
	for (int ks = 0; ks < 2; ++ks) {
		const uint4 a4 = *reinterpret_cast<const uint4*>(s_qa + ((mt * 2 + ks) * 32 + lane) * 4);
		qa[ks][0] = a4.x; qa[ks][1] = a4.y; qa[ks][2] = a4.z; qa[ks][3] = a4.w;
	}
	asm volatile("barrier.cluster.wait.aligned;" ::: "memory");  // the peers' receive mbarriers are initialised
	if (late && has_tile) issue_tile(true, false);  // tiles 2, 3: K rows now, V rows after Q.K of tile 0
	// 3. the warpgroup's tiles as they land, one online-softmax step each: Q.K (+ the new block with the last tile), V^T,
	// masks, running row max, P in FP32, its row sums, E4M3 P fragments, P.V
	const int wgb = 1 + wg;
	auto wgbar = [&]() { asm volatile("bar.sync %0, 128;" :: "r"(wgb) : "memory"); };
	// softmax state of this thread's row pair, as in full_verify_kernel
	float mx_lo = NEG_INF, mx_hi = NEG_INF, l_lo = 0.f, l_hi = 0.f;
	float accw[8][4];
#pragma unroll
	for (int j = 0; j < 8; ++j) { accw[j][0] = accw[j][1] = accw[j][2] = accw[j][3] = 0.f; }
	uint32_t pf0[4] = {0u, 0u, 0u, 0u}, pf1[4] = {0u, 0u, 0u, 0u}, pm[4] = {0u, 0u, 0u, 0u};
	float sc[32], scm[NB];
#pragma unroll
	for (int i = 0; i < NB; ++i) scm[i] = 0.f;
	// cached key p is visible to token t iff p < k1 and p > seq + t - window
	auto mask_tile = [&](float* sv, int tbase) {
#pragma unroll
		for (int nt = 0; nt < 8; ++nt) {
			if (tbase + nt * 8 + 7 < k1 && tbase + nt * 8 > seq + (L - 1) - window) continue;
#pragma unroll
			for (int e = 0; e < 2; ++e) {
				const int pk = tbase + nt * 8 + 2 * t4 + e;
				if (!((pk < k1) && (pk > seq + tok_lo - window))) sv[4 * nt + e] = NEG_INF;
				if (!((pk < k1) && (pk > seq + tok_hi - window))) sv[4 * nt + 2 + e] = NEG_INF;
			}
		}
	};
#pragma unroll
	for (int t = 0; t < TPW; ++t) {
		const bool blk = (t == TPW - 1);  // this step also takes the new block
		if (tq == t) { cp_wait<0>(); fence_proxy_async(); }  // this warp's K and V rows of the tile landed
		wgbar();
		{
			// with 2-CTA clusters, warpgroups 2, 3 issue their Q.K after 0, 1 (staggers the tensor-core work)
			if (NSR == 2 && wg >= NWG / 2) asm volatile("bar.sync %0, %1;" :: "r"(5 + t), "r"(128 * NWG) : "memory");
			const uint64_t dk = make_desc_sw64(smem_u32(kt + (wg * KPW + 64 * t) * H_ROWB));
			FENCE_ACC32(sc);
			if (blk) FENCE_NEW(scm);
			wg_fence();
			wgmma_64x64x32_e4m3(sc, qa[0], dk, 0);
			wgmma_64x64x32_e4m3(sc, qa[1], dk + 2, 1);
			if (blk) {
				const uint64_t dm = make_desc_sw64(smem_u32(kt + KPC * H_ROWB));
				wgmma_new_block<L>(scm, qa[0], dm, 0);
				wgmma_new_block<L>(scm, qa[1], dm + 2, 1);
			}
			wg_commit();
			if (NSR == 2 && wg < NWG / 2) asm volatile("bar.arrive %0, %1;" :: "r"(5 + t), "r"(128 * NWG) : "memory");
		}
		if (t == 0 && late && has_tile) issue_tile(false, true);  // the V rows of tiles 2, 3
		// this warp's V tile -> V^T buffer t & 1 while Q.K runs (the buffer's last reader, P.V of tile t - 2, has retired)
		if (tq == t) {
#pragma unroll
			for (int r = 0; r < 4; ++r)
				transpose_v<H_ROWB, false>(vt + (wg * KPW + 64 * t) * H_ROWB, 0, vtb + (t & 1) * VT_BYTES, r, lane);
		}
		if (blk && mt < 2) transpose_v<H_ROWB, false>(vt + KPC * H_ROWB, 0, vtb + 2 * VT_BYTES, mt, lane);
		if (tq == t || (blk && mt < 2)) fence_proxy_async();
		wg_wait<0>();  // Q.K of this tile and P.V of the previous one
		FENCE_ACC32(sc);
		if (blk) FENCE_NEW(scm);
		{ float* d_ = &accw[0][0]; FENCE_ACC32(d_); }
		asm volatile("" : : "r"(pf0[0]), "r"(pf0[1]), "r"(pf0[2]), "r"(pf0[3]), "r"(pf1[0]), "r"(pf1[1]), "r"(pf1[2]), "r"(pf1[3]) : "memory");
		const int p0 = k0 + wg * KPW + 64 * t;  // position of the tile's first key
		if (p0 + 63 >= k1 || p0 <= seq + (L - 1) - window) mask_tile(sc, p0);
		float tm_lo = NEG_INF, tm_hi = NEG_INF;
		thread_max(sc, 32, tm_lo, tm_hi);
		if (blk) {  // the new block: causal inside the L tokens; no keys in the other warpgroups
#pragma unroll
			for (int nt = 0; nt < NB / 4; ++nt)
#pragma unroll
				for (int e = 0; e < 2; ++e) {
					const int j = 8 * nt + 2 * t4 + e;
					if (!newtok || j > tok_lo) scm[4 * nt + e] = NEG_INF;
					if (!newtok || j > tok_hi) scm[4 * nt + 2 + e] = NEG_INF;
				}
			thread_max(scm, NB, tm_lo, tm_hi);
		}
		raise_max<false>(tm_lo, tm_hi, scale, mx_lo, mx_hi, l_lo, l_hi, &accw[0][0]);
		float pr[32];
		scores_to_p(sc, pr, 32, scale, mx_lo, mx_hi, l_lo, l_hi);
		p_fragments(pr, pf0, pf1);
		if (blk) {  // keys L .. 31 of the block's k-step: P = 0
			float pn[NB];
			scores_to_p(scm, pn, NB, scale, mx_lo, mx_hi, l_lo, l_hi);
			pm[0] = pack_e4m3x4(pn[0], pn[1], (NB > 4) ? pn[NB - 4] : 0.f, (NB > 4) ? pn[NB - 3] : 0.f);
			pm[1] = pack_e4m3x4(pn[2], pn[3], (NB > 4) ? pn[NB - 2] : 0.f, (NB > 4) ? pn[NB - 1] : 0.f);
		}
		wgbar();  // the warpgroup's V^T buffers are complete
		{
			const uint64_t dv = make_desc_sw64(smem_u32(vtb + (t & 1) * VT_BYTES));
			float* accp = &accw[0][0];
			FENCE_ACC32(accp);
			wg_fence();
			wgmma_64x64x32_e4m3(accp, pf0, dv, 1);
			wgmma_64x64x32_e4m3(accp, pf1, dv + 2, 1);
			if (blk) wgmma_64x64x32_e4m3(accp, pm, make_desc_sw64(smem_u32(vtb + 2 * VT_BYTES)), 1);
			wg_commit();
		}
	}
	wg_wait<0>();
	{ float* d_ = &accw[0][0]; FENCE_ACC32(d_); }
	asm volatile("" : : "r"(pf0[0]), "r"(pf0[1]), "r"(pf0[2]), "r"(pf0[3]), "r"(pf1[0]), "r"(pf1[1]), "r"(pf1[2]), "r"(pf1[3]),
							 "r"(pm[0]), "r"(pm[1]), "r"(pm[2]), "r"(pm[3]) : "memory");
	// the row sums of the 4 threads of a row (FA3's finalize)
	l_lo += __shfl_xor_sync(FULLMASK, l_lo, 2); l_lo += __shfl_xor_sync(FULLMASK, l_lo, 1);
	l_hi += __shfl_xor_sync(FULLMASK, l_hi, 2); l_hi += __shfl_xor_sync(FULLMASK, l_hi, 1);
	// 4. the warpgroups' partials -> smem (over kt / vt) -> combined rows; rows owned by another rank go there over DSMEM
	__syncthreads();
	{
		float* cw = comb + (size_t)wg * 64 * 68;
		const int r_lo = 16 * mt + g, r_hi = r_lo + 8;
#pragma unroll
		for (int j = 0; j < 8; ++j) {
			*reinterpret_cast<float2*>(cw + r_lo * 68 + 8 * j + 2 * t4) = make_float2(accw[j][0], accw[j][1]);
			*reinterpret_cast<float2*>(cw + r_hi * 68 + 8 * j + 2 * t4) = make_float2(accw[j][2], accw[j][3]);
		}
		if (t4 == 0) {
			*reinterpret_cast<float2*>(cw + r_lo * 68 + 64) = make_float2(mx_lo, l_lo);
			*reinterpret_cast<float2*>(cw + r_hi * 68 + 64) = make_float2(mx_hi, l_hi);
		}
	}
	__syncthreads();
	const int d = 4 * (tid & 15), lr = tid >> 4;  // thread: dims d .. d + 3 of rows lr and lr + 32
	// partials merge like the tiles of one online softmax: each is rescaled by exp2((its maximum - the common one) * scale)
	auto combine_row = [&](int R, float& M, float& Ls, float4& o) {  // the 4 warpgroups' partials of row R
		float mw[NWG];
		M = NEG_INF;
#pragma unroll
		for (int w = 0; w < NWG; ++w) { mw[w] = comb[((size_t)w * 64 + R) * 68 + 64]; M = fmaxf(M, mw[w]); }
		o = make_float4(0.f, 0.f, 0.f, 0.f);
		Ls = 0.f;
#pragma unroll
		for (int w = 0; w < NWG; ++w) {
			const float wgt = max_scale(mw[w], M, scale);
			const float4 x = *reinterpret_cast<const float4*>(comb + ((size_t)w * 64 + R) * 68 + d);
			o.x += wgt * x.x; o.y += wgt * x.y; o.z += wgt * x.z; o.w += wgt * x.w; Ls += wgt * comb[((size_t)w * 64 + R) * 68 + 65];
		}
	};
	auto send_row = [&](int owner, int slot_row, float M, float Ls, float4 o) {  // into the owner's s_rcv / s_rcvml
		uint32_t ob, dst;
		asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ob) : "r"(rbar), "r"((uint32_t)owner));
		asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(smem_u32(s_rcv + slot_row * 64 + d)), "r"((uint32_t)owner));
		asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];" :: "r"(dst), "f"(o.x), "f"(o.y), "r"(ob) : "memory");
		asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];" :: "r"(dst + 8u), "f"(o.z), "f"(o.w), "r"(ob) : "memory");
		if ((tid & 15) == 0) {
			uint32_t dml;
			asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dml) : "r"(smem_u32(s_rcvml + slot_row * 2)), "r"((uint32_t)owner));
			asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];" :: "r"(dml), "f"(M), "f"(Ls), "r"(ob) : "memory");
		}
	};
	float Mo = NEG_INF, Lo = 0.f;
	float4 Oo = make_float4(0.f, 0.f, 0.f, 0.f);
	int own_row = -1;
#pragma unroll
	for (int hh = 0; hh < 2; ++hh) {
		const int R = 32 * hh + lr, owner = R / ORW;
		float M, Ls;
		float4 o;
		combine_row(R, M, Ls, o);
		if (owner == rank) {
			Mo = M; Lo = Ls; Oo = o; own_row = R;
		} else {
			const int src_slot = rank - (rank > owner ? 1 : 0);  // the sender's slot among the owner's NSR - 1 sources
			send_row(owner, src_slot * ORW + (R - owner * ORW), M, Ls, o);
		}
	}
	// 5. owner: the other ranks' rows landed -> merge, RMSNorm, gate, store (16 threads per row, 4 dims each). With 3 ranks
	// some threads own no row: they run along on row 0 of the receive buffer (the shuffles need the whole warp) and skip the store.
	{
		mbar_wait_once(rbar);
		const int lrow = (own_row >= 0) ? own_row - rank * ORW : 0;
		float M = Mo;
		float ms[NSR - 1], ls[NSR - 1];
		float4 os[NSR - 1];
#pragma unroll
		for (int q = 0; q < NSR - 1; ++q) {
			ms[q] = s_rcvml[(q * ORW + lrow) * 2]; ls[q] = s_rcvml[(q * ORW + lrow) * 2 + 1];
			os[q] = *reinterpret_cast<const float4*>(s_rcv + (q * ORW + lrow) * 64 + d);
			M = fmaxf(M, ms[q]);
		}
		const float wo = max_scale(Mo, M, scale);
		float4 o = make_float4(wo * Oo.x, wo * Oo.y, wo * Oo.z, wo * Oo.w);
		float Lt = wo * Lo;
#pragma unroll
		for (int q = 0; q < NSR - 1; ++q) {
			const float wq = max_scale(ms[q], M, scale);
			o.x += wq * os[q].x; o.y += wq * os[q].y; o.z += wq * os[q].z; o.w += wq * os[q].w; Lt += wq * ls[q];
		}
		const int row = max(own_row, 0);
		const uint2 gw = *reinterpret_cast<const uint2*>(s_gate + row * 128 + 8 * (tid & 15));
		const int tok = tok0 + (row >> 3), hq = kvh * 8 + (row & 7);
		store_gated_row4(o, Lt, gw, p.norm_v16, p.out + (size_t)(b * L + tok) * (HQ * D) + hq * D + d, own_row >= 0);
	}
}

// Host side
static int num_sms() {
	static int n = 0;
	if (!n) {
		int dev = 0;
		cudaGetDevice(&dev);
		cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
	}
	return n;
}

template <typename Kernel>
static void set_smem(Kernel kernel, int bytes) {
	TORCH_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) == cudaSuccess,
							"muse fused attention: cannot reserve ", bytes, " B of shared memory");
}

template <typename Kernel>
static void launch(Kernel kernel, dim3 grid, int threads, int smem, int cluster, const Params& p, cudaStream_t stream) {
	cudaLaunchConfig_t cfg = {};
	cfg.gridDim = grid;
	cfg.blockDim = dim3(threads, 1, 1);
	cfg.dynamicSmemBytes = smem;
	cfg.stream = stream;
	cudaLaunchAttribute attr[1];
	attr[0].id = cudaLaunchAttributeClusterDimension;
	attr[0].val.clusterDim.x = cluster;
	attr[0].val.clusterDim.y = 1;
	attr[0].val.clusterDim.z = 1;
	cfg.attrs = attr;
	cfg.numAttrs = cluster > 1 ? 1 : 0;
	const cudaError_t err = cudaLaunchKernelEx(&cfg, kernel, p);
	TORCH_CHECK(err == cudaSuccess, "muse fused attention launch failed: ", cudaGetErrorString(err));
}

// Whether `clusters` clusters of 3 fit on the GPU at once (else clusters of 2 run the sliding verify).
template <int L>
static bool sliding_verify_three_ranks(int clusters) {
	static int max_clusters = -1;
	if (max_clusters < 0) {
		cudaLaunchConfig_t cfg = {};
		cfg.gridDim = dim3(3 * MAX_BATCH, 1, 1);
		cfg.blockDim = dim3(512, 1, 1);
		cfg.dynamicSmemBytes = SlidingVerifyCfg<3>::SMEM;
		cudaLaunchAttribute attr[1];
		attr[0].id = cudaLaunchAttributeClusterDimension;
		attr[0].val.clusterDim.x = 3;
		attr[0].val.clusterDim.y = 1;
		attr[0].val.clusterDim.z = 1;
		cfg.attrs = attr;
		cfg.numAttrs = 1;
		if (cudaOccupancyMaxActiveClusters(&max_clusters, sliding_verify_kernel<3, L>, &cfg) != cudaSuccess) {
			cudaGetLastError();
			max_clusters = 0;
		}
	}
	return 3 * clusters <= num_sms() && clusters <= max_clusters;
}

template <int L>
static void launch_verify(const Params& p, int nsm, cudaStream_t stream) {
	static bool attrs_set = false;
	if (!attrs_set) {
		set_smem(full_verify_kernel<L>, FV_SMEM);
		set_smem(sliding_verify_kernel<2, L>, SlidingVerifyCfg<2>::SMEM);
		set_smem(sliding_verify_kernel<3, L>, SlidingVerifyCfg<3>::SMEM);
		set_smem(sliding_verify_kernel<8, L>, SlidingVerifyCfg<8>::SMEM);
		attrs_set = true;
	}
	const int clusters = p.batch * HKV * (L / 8);
	if (p.window == 0)
		launch(full_verify_kernel<L>, dim3(nsm), 640, FV_SMEM, 1, p, stream);
	else if (clusters <= 8)  // few requests: 8 ranks of 256 window keys each (shorter per-CTA chains)
		launch(sliding_verify_kernel<8, L>, dim3(8 * clusters), 512, SlidingVerifyCfg<8>::SMEM, 8, p, stream);
	else if (sliding_verify_three_ranks<L>(clusters))
		launch(sliding_verify_kernel<3, L>, dim3(3 * clusters), 512, SlidingVerifyCfg<3>::SMEM, 3, p, stream);
	else
		launch(sliding_verify_kernel<2, L>, dim3(2 * clusters), 512, SlidingVerifyCfg<2>::SMEM, 2, p, stream);
}

}  // namespace muse_attn

// qkv            bf16 [batch * q_len, >= 36 * 64] (unit stride), the fused projection output
// positions      int64 [batch * q_len]; cos_sin float32 [max_position, 64] (sliding layers)
// cache_seqlens  int32 [batch], including this step's tokens; page_table int32 [batch, width], page size 1
// cache_loc      int64 [batch * q_len]; k_cache, v_cache uint8 [rows, 128] (E4M3)
// part_ml, part_o float32 (split-KV partials) and counters int32 (zero-initialised) workspaces; out bf16 [batch * q_len, 16 * 64]
void muse_fused_attention(torch::Tensor qkv, torch::Tensor positions, torch::Tensor cos_sin, torch::Tensor cache_seqlens,
													torch::Tensor page_table, torch::Tensor cache_loc, torch::Tensor k_cache, torch::Tensor v_cache,
													torch::Tensor part_ml, torch::Tensor part_o, torch::Tensor counters, torch::Tensor out, int64_t q_len,
													int64_t window, double scale_log2) {
	using namespace muse_attn;
	const int batch = (int)cache_seqlens.size(0);
	TORCH_CHECK(q_len == 8 || q_len == 16, "q_len must be 8 or 16");
	TORCH_CHECK(batch >= 1 && batch <= MAX_BATCH, "batch must be in [1, 32]");
	TORCH_CHECK(window == 0 || window == 2048, "window must be 0 (full) or 2048");
	TORCH_CHECK(qkv.scalar_type() == at::kBFloat16 && qkv.dim() == 2 && qkv.stride(1) == 1, "qkv: bf16 [tokens, width]");
	TORCH_CHECK(qkv.size(0) == batch * q_len && qkv.size(1) >= (2 * HQ + 2 * HKV) * D, "qkv shape");
	TORCH_CHECK(positions.scalar_type() == at::kLong && positions.numel() >= batch * q_len, "positions: int64");
	TORCH_CHECK(cos_sin.scalar_type() == at::kFloat && cos_sin.is_contiguous() && cos_sin.size(-1) == D, "cos_sin: float32 [*, 64]");
	TORCH_CHECK(cache_seqlens.scalar_type() == at::kInt && cache_seqlens.is_contiguous(), "cache_seqlens: int32");
	TORCH_CHECK(page_table.scalar_type() == at::kInt && page_table.dim() == 2 && page_table.stride(1) == 1 &&
							page_table.size(0) >= batch, "page_table: int32 [batch, width]");
	TORCH_CHECK(cache_loc.scalar_type() == at::kLong && cache_loc.numel() >= batch * q_len && cache_loc.is_contiguous(), "cache_loc: int64");
	TORCH_CHECK(k_cache.scalar_type() == at::kByte && v_cache.scalar_type() == at::kByte && k_cache.size(-1) == ROW_BYTES &&
							v_cache.size(-1) == ROW_BYTES && k_cache.is_contiguous() && v_cache.is_contiguous(), "k/v cache: uint8 [rows, 128]");
	TORCH_CHECK(out.scalar_type() == at::kBFloat16 && out.is_contiguous() && out.numel() == (int64_t)batch * q_len * HQ * D, "out");
	const int nsm = num_sms();
	TORCH_CHECK(part_ml.numel() >= (int64_t)2 * (nsm + MAX_BATCH) * 128 * 2 && part_o.numel() >= (int64_t)2 * (nsm + MAX_BATCH) * 128 * 64 &&
							counters.numel() >= 4096, "workspace too small");

	Params p;
	p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
	p.positions = positions.data_ptr<int64_t>();
	p.cos_sin = cos_sin.data_ptr<float>();
	p.cache_seqlens = cache_seqlens.data_ptr<int>();
	p.page_table = page_table.data_ptr<int>();
	p.cache_loc = cache_loc.data_ptr<int64_t>();
	p.k_cache = k_cache.data_ptr<uint8_t>();
	p.v_cache = v_cache.data_ptr<uint8_t>();
	p.part_ml = part_ml.data_ptr<float>();
	p.part_o = part_o.data_ptr<float>();
	p.counters = counters.data_ptr<int>();
	p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
	p.qkv_stride = (int)qkv.stride(0);
	p.page_table_stride = (int)page_table.stride(0);
	p.batch = batch;
	p.window = (int)window;
	p.scale_log2 = (float)scale_log2;
	const int qk_rows = (HQ + HKV) * batch * (int)q_len;  // the stock QK-norm kernel's BLOCK_M (_triton_config)
	p.qk_tree = qk_rows < 1024 ? 0 : qk_rows < 8192 ? 1 : 2;
	p.norm_v16 = batch * (int)q_len > nsm;  // the stock norm-gate kernel's vector choice (select_config)
	const cudaStream_t stream = at::cuda::getCurrentCUDAStream();

	if (q_len == 8) launch_verify<8>(p, nsm, stream);
	else launch_verify<16>(p, nsm, stream);
}
