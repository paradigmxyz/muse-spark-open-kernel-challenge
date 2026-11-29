// Fused TARGET_VERIFY attention for MuseSpark on SM90: QK norm + RoPE, FP8 KV store, paged FP8 attention,
// output norm + gate. qkv [T, 2304] bf16: q (16 heads) | k (2) | v (2) | gate (16), head_dim 64; caches
// [slots, 128] E4M3, page size 1. Rounding points follow the unfused path: q and k normalized in fp32, to bf16,
// rotated in fp32, to bf16, to E4M3 (saturating); v bf16 to E4M3. QK and PV accumulate in fp32; P is rounded
// to E4M3 for PV and the denominator sums the unrounded P. Splits add fp32 partials with atomics in no fixed
// order, so results can differ in the last bf16 bit between runs. A per-request grid waits in-kernel: at
// most two CTAs per SM.
// Lossless under RULES-SERVING.md "Lossless": rounding points are stock's; only the grouping of keys before
// the fp32 sums differs. Grid plan and agreement: kernels/ops/attention/muse_spark_verify_attention.py.

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include "sm90_ptx.cuh"

#include <algorithm>
#include <cstdint>
#include <type_traits>

namespace sglang {

namespace muse_spark_verify_attention {

using muse_ptx::add_partial4;
using muse_ptx::mbar_arrive;
using muse_ptx::mbar_init;
using muse_ptx::mbar_wait;
using muse_ptx::smem_u32;
using muse_ptx::wg_commit;
using muse_ptx::wg_fence;
using muse_ptx::wg_wait;

constexpr int kQueryTokens = 8;
// A launch may run both 8-row halves of a lone request's 16-row block; the second half computes the first's new rows.
constexpr int kMaxNewRows = 2 * kQueryTokens;
constexpr int kQueryHeads = 16;
constexpr int kHeadDim = 64;
// qkv row: q 1024 | k 128 | v 128 | gate 1024 (bf16); a cache row: 2 KV heads x 64 E4M3.
constexpr int kQkvWidth = 2304;
constexpr int kKeyOffset = 1024;
constexpr int kGateOffset = 1280;
constexpr int kOutWidth = kQueryHeads * kHeadDim;
constexpr int kTile = 64;
constexpr int kRowBytes = 128;
constexpr int kStageBytes = kTile * kRowBytes;
constexpr int kStages = 3;
constexpr int kConsumerThreads = 256;
constexpr int kProducerThreads = 128;
constexpr int kMaxRequests = 32;
constexpr int kProducerRegisters = 32;
// Flat CTAs run two per SM at 80 registers per thread; producers hand their surplus to consumers.
constexpr int kFlatConsumerRegisters =
		(80 * (kConsumerThreads + kProducerThreads) - kProducerRegisters * kProducerThreads) / kConsumerThreads / 8 * 8;
// Flat partition: virtual keys charged between requests for a CTA's per-request work.
constexpr int kRequestGapKeys = 600;

// Workspace: fp32 numerators [request * copies + copy][query][head][64], then denominators,
// then int32 counters.
constexpr int kPartialRows = kMaxRequests * kQueryTokens * kQueryHeads;
constexpr int64_t kPartialValues = static_cast<int64_t>(kPartialRows) * kHeadDim;
// Per request: two alternating arrival banks (in keys) and an epoch; the last CTA clears the other bank and
// advances the epoch, so the next launch starts from zero without a reset pass.
constexpr int kArrivalsEven = 0;
constexpr int kArrivalsOdd = kMaxRequests;
constexpr int kEpochs = 2 * kMaxRequests;
constexpr int kCounters = 3 * kMaxRequests;
constexpr int64_t kWorkspaceElems = kPartialValues + kPartialRows + kCounters;

struct Params;
struct TreeParams;

// Chosen by plan() in muse_spark_verify_attention.py. Grid splits x requests; one_tile: one 64-key
// tile per split; copies: partial copies the splits add to (1 or 8).
template <bool kOneTile, int kCopies, bool kTree = false, int kTreeRows = kMaxNewRows>
struct PerRequest {
	using ParamsT = std::conditional_t<kTree, TreeParams, Params>;
	static constexpr bool tree = kTree;
	static constexpr int tree_rows = kTreeRows;
	static constexpr bool flat = false;
	static constexpr bool one_tile = kOneTile;
	static constexpr int copies = kCopies;
};
// Full attention over several requests: one grid row partitions all their keys; a second launch finalizes.
struct Flat {
	using ParamsT = Params;
	static constexpr bool tree = false;
	static constexpr bool flat = true;
	static constexpr bool one_tile = false;
	static constexpr int copies = 1;
};

// split_reciprocal: ceil(2^32 / splits).
// halves: 2 when each request's 16 rows run as two virtual requests (2 * request + half) in one grid; batch counts
// virtual requests.
struct Params {
	const bf16_t* qkv;
	const int* cache_seqlens;
	const int64_t* cache_loc;
	uint8_t* k_cache;
	uint8_t* v_cache;
	const int* page_table;
	const float* cos_sin;
	bf16_t* out;
	float* partial_values;
	float* partial_denominators;
	int* counters;
	int batch;
	int page_table_columns;
	int window;
	int halves;
	int split_count;
	unsigned split_reciprocal;
	float scale_log2;
	float qk_norm_eps;
	float out_norm_eps;
};

// Keep the chain kernel parameter ABI unchanged. Only tree specializations receive metadata.
struct TreeParams : Params {
	const int* tree_ancestors;  // [real request][halves * 8], self included, parents before children
	const int* tree_depth;
};

// Tree metadata is produced on-device from parent-before-child nodes, with self included.
template <int kRows>
SGL_DEVICE int tree_half_position(const TreeParams& p, int request, int half, int prefix, bool last) {
	int depth = last ? 0 : kMaxNewRows;
#pragma unroll
	for (int row = 0; row < kQueryTokens; ++row) {
		const int value = __ldg(p.tree_depth + request * kRows + half * kQueryTokens + row);
		depth = last ? max(depth, value) : min(depth, value);
	}
	return prefix + depth;
}

SGL_DEVICE bool tree_key_visible(
		const int* depth, unsigned ancestors, int position, int prefix, int key, int key_end, int window) {
	if (key >= key_end) return false;
	const int begin = window ? max(0, position + 1 - window) : 0;
	if (key < prefix) return key >= begin;
	const int node = key - prefix;
	if (!((ancestors >> node) & 1)) return false;
	return !window || prefix + __ldg(depth + node) >= begin;
}

// Cached tokens before this launch's rows; captured padding rows may be shorter and see only their own rows.
__device__ __forceinline__ int cached_before_block(const Params& p, int request) {
	return max(__ldg(p.cache_seqlens + request) - kQueryTokens, 0);
}

struct KeySegment {
	int request;
	int begin;
	int end;
};

// K/V stages are 64 x 128-byte tiles, 16-byte chunks swizzled by row for WGMMA; query_storage holds
// the staged bf16 queries, then per KV head two alternating transposed-V tiles.
struct SharedState {
	uint8_t keys[kStages * kStageBytes];
	uint8_t values[kStages * kStageBytes];
	uint64_t keys_ready[kStages];
	uint64_t stage_ready[kStages];
	uint64_t stage_consumed[kStages];
	int page_indices[2 * kStages * kTile];
	alignas(1024) uint8_t query_storage[4 * 4096];
	alignas(1024) uint8_t fp8_queries[2 * 4096];
	bf16_t raw_new_kv[kMaxNewRows * 4 * kHeadDim];  // keys [new row][kv head][64], then values
	uint8_t new_keys[kMaxNewRows * kRowBytes];
	uint8_t new_values[kMaxNewRows * kRowBytes];
	float rope_cos[kMaxNewRows * 32];  // from the first new row's position
	float rope_sin[kMaxNewRows * 32];
	long long new_cache_rows[kQueryTokens];
	int barrier_epoch;
	KeySegment segments[kMaxRequests];
	int segment_count;
};

SGL_DEVICE void copy_new_row(SharedState& shared, int offset, int source) {
	*reinterpret_cast<uint4*>(shared.keys + offset) = *reinterpret_cast<const uint4*>(shared.new_keys + source);
	*reinterpret_cast<uint4*>(shared.values + offset) = *reinterpret_cast<const uint4*>(shared.new_values + source);
}
SGL_DEVICE void cp_async16(uint32_t dst, const void* src, int src_bytes) {
	asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(src_bytes));
}
SGL_DEVICE void cp_async16_pred(uint32_t dst, const void* src, int src_bytes, bool pred) {
	asm volatile(
			"{\n .reg .pred q;\n setp.ne.b32 q, %3, 0;\n @q cp.async.cg.shared.global [%0], [%1], 16, %2;\n}\n" ::"r"(dst),
			"l"(src),
			"r"(src_bytes),
			"r"((int)pred));
}
SGL_DEVICE void cp_async4(uint32_t dst, const void* src) {
	asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(dst), "l"(src));
}
SGL_DEVICE void cp_async8(uint32_t dst, const void* src) {
	asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(dst), "l"(src));
}
SGL_DEVICE void cp_commit() {
	asm volatile("cp.async.commit_group;\n" ::);
}
template <int N>
SGL_DEVICE void cp_wait() {
	asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

SGL_DEVICE void mbar_fence_init() {
	asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
SGL_DEVICE void cp_async_mbar_arrive(uint64_t* bar) {
	asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}

template <bool kFlat>
SGL_DEVICE void consumer_sync() {
	if constexpr (kFlat) {
		asm volatile("bar.sync 1, %0;\n" ::"n"(kConsumerThreads) : "memory");
	} else {
		__syncthreads();
	}
}
SGL_DEVICE void warpgroup_sync(int warpgroup) {
	asm volatile("bar.sync %0, 128;\n" ::"r"(3 + warpgroup) : "memory");
}

SGL_DEVICE void fence_proxy_async() {
	asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}
// Pins an accumulator in its register across a WGMMA group: a WGMMA whose operands move
// between registers inside the pipeline is serialized.
SGL_DEVICE void reg_fence(float& r) {
	asm volatile("" : "+f"(r)::"memory");
}
SGL_DEVICE void reg_fence(uint32_t& r) {
	asm volatile("" : "+r"(r));
}
SGL_DEVICE void reg_fence(float (&acc)[32]) {
#pragma unroll
	for (int e = 0; e < 32; ++e)
		reg_fence(acc[e]);
}
SGL_DEVICE void reg_fence(uint32_t (&p)[2][4]) {
#pragma unroll
	for (int e = 0; e < 8; ++e)
		reg_fence(p[e >> 2][e & 3]);
}

SGL_DEVICE void wgmma_qk(float (&d)[32], uint64_t desc_q, uint64_t desc_k, int accumulate) {
	asm volatile(
			"{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
			"wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
			"{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
			"%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
			"%32, %33, p, 1, 1;\n}\n"
			: "+f"(d[0]),
				"+f"(d[1]),
				"+f"(d[2]),
				"+f"(d[3]),
				"+f"(d[4]),
				"+f"(d[5]),
				"+f"(d[6]),
				"+f"(d[7]),
				"+f"(d[8]),
				"+f"(d[9]),
				"+f"(d[10]),
				"+f"(d[11]),
				"+f"(d[12]),
				"+f"(d[13]),
				"+f"(d[14]),
				"+f"(d[15]),
				"+f"(d[16]),
				"+f"(d[17]),
				"+f"(d[18]),
				"+f"(d[19]),
				"+f"(d[20]),
				"+f"(d[21]),
				"+f"(d[22]),
				"+f"(d[23]),
				"+f"(d[24]),
				"+f"(d[25]),
				"+f"(d[26]),
				"+f"(d[27]),
				"+f"(d[28]),
				"+f"(d[29]),
				"+f"(d[30]),
				"+f"(d[31])
			: "l"(desc_q), "l"(desc_k), "r"(accumulate));
}
SGL_DEVICE void wgmma_pv(float (&d)[32], const uint32_t* p, uint64_t desc_v) {
	asm volatile(
			"wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
			"{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
			"%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
			"{%32, %33, %34, %35}, %36, 1, 1, 1;\n"
			: "+f"(d[0]),
				"+f"(d[1]),
				"+f"(d[2]),
				"+f"(d[3]),
				"+f"(d[4]),
				"+f"(d[5]),
				"+f"(d[6]),
				"+f"(d[7]),
				"+f"(d[8]),
				"+f"(d[9]),
				"+f"(d[10]),
				"+f"(d[11]),
				"+f"(d[12]),
				"+f"(d[13]),
				"+f"(d[14]),
				"+f"(d[15]),
				"+f"(d[16]),
				"+f"(d[17]),
				"+f"(d[18]),
				"+f"(d[19]),
				"+f"(d[20]),
				"+f"(d[21]),
				"+f"(d[22]),
				"+f"(d[23]),
				"+f"(d[24]),
				"+f"(d[25]),
				"+f"(d[26]),
				"+f"(d[27]),
				"+f"(d[28]),
				"+f"(d[29]),
				"+f"(d[30]),
				"+f"(d[31])
			: "r"(p[0]), "r"(p[1]), "r"(p[2]), "r"(p[3]), "l"(desc_v));
}
SGL_DEVICE uint64_t desc_swizzle64(uint32_t addr) {
	return static_cast<uint64_t>((addr & 0x3FFFF) >> 4) | (uint64_t{1} << 16) | (uint64_t{512 >> 4} << 32) |
				 (uint64_t{2} << 62);
}

SGL_DEVICE void ldmatrix_x4_trans(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
	asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
							 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
							 : "r"(addr));
}
SGL_DEVICE void stmatrix_x4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
	asm volatile(
			"stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" ::"r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3)
			: "memory");
}
SGL_DEVICE uint32_t byte_permute(uint32_t a, uint32_t b, uint32_t selector) {
	uint32_t d;
	asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(selector));
	return d;
}

SGL_DEVICE float exp2_fast(float x) {
	float y;
	asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
	return y;
}
SGL_DEVICE float sigmoid(float x) {
	return __fdividef(1.f, 1.f + __expf(-x));
}
SGL_DEVICE float round_bf16(float x) {
	return __bfloat162float(__float2bfloat16_rn(x));
}
// Four fp32 values to E4M3, saturating.
SGL_DEVICE uint32_t pack_e4m3(float x0, float x1, float x2, float x3) {
	uint16_t lo, hi;
	asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(x0), "f"(x1));
	asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(x2), "f"(x3));
	return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}
// The same, also adding the unrounded values to `sum`.
SGL_DEVICE uint32_t pack_e4m3_sum(float x0, float x1, float x2, float x3, float& sum) {
	sum += (x0 + x1) + (x2 + x3);
	return pack_e4m3(x0, x1, x2, x3);
}
// Two pairs of fp16 values to E4M3, saturating.
SGL_DEVICE uint32_t pack_e4m3_from_half(uint32_t h01, uint32_t h23) {
	__half2_raw a, b;
	a.x = static_cast<unsigned short>(h01 & 0xffffu);
	a.y = static_cast<unsigned short>(h01 >> 16);
	b.x = static_cast<unsigned short>(h23 & 0xffffu);
	b.y = static_cast<unsigned short>(h23 >> 16);
	const uint32_t lo = __nv_cvt_halfraw2_to_fp8x2(a, __NV_SATFINITE, __NV_E4M3);
	const uint32_t hi = __nv_cvt_halfraw2_to_fp8x2(b, __NV_SATFINITE, __NV_E4M3);
	return (lo & 0xffffu) | (hi << 16);
}
SGL_DEVICE uint32_t pack_half2(float lo, float hi) {
	__half2 h = __floats2half2_rn(lo, hi);
	return *reinterpret_cast<uint32_t*>(&h);
}
SGL_DEVICE void unpack_bf16x8(const uint4& packed, float* x) {
	const bf16x2_t* pairs = reinterpret_cast<const bf16x2_t*>(&packed);
#pragma unroll
	for (int e = 0; e < 4; ++e) {
		const float2 f = __bfloat1622float2(pairs[e]);
		x[2 * e] = f.x;
		x[2 * e + 1] = f.y;
	}
}

SGL_DEVICE void red_add(float* address, float x) {
	asm volatile("red.global.add.f32 [%0], %1;" ::"l"(address), "f"(x) : "memory");
}
SGL_DEVICE int atomic_add_acq_rel(int* address, int value) {
	int old;
	asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(address), "r"(value) : "memory");
	return old;
}
__device__ __noinline__ void trap_stuck_barrier() {
	__trap();
}
// The acquire fence makes the other CTAs' partials visible; the trap ends a grid that cannot complete.
SGL_DEVICE void wait_counter(const int* counter, int target) {
	unsigned polls = 0;
	for (;;) {
		int value;
		asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];\n" : "=r"(value) : "l"(counter) : "memory");
		if (value >= target) {
			asm volatile("fence.acquire.gpu;" ::: "memory");
			break;
		}
		if (++polls > (1u << 24)) trap_stuck_barrier();
		__nanosleep(64);
	}
}

SGL_DEVICE float quad_max(float v) {
	v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
	v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
	return v;
}
SGL_DEVICE float quad_sum(float v) {
	v += __shfl_xor_sync(0xffffffffu, v, 1);
	v += __shfl_xor_sync(0xffffffffu, v, 2);
	return v;
}
SGL_DEVICE float octet_sum(float v) {
	v += __shfl_xor_sync(0xffffffffu, v, 1);
	v += __shfl_xor_sync(0xffffffffu, v, 2);
	v += __shfl_xor_sync(0xffffffffu, v, 4);
	return v;
}
SGL_DEVICE int warp_uniform(int x) {
	return __shfl_sync(0xffffffffu, x, 0);
}
SGL_DEVICE int div_floor(int x, int d) {
	const float reciprocal = __fdividef(1.f, __int2float_rn(d));
	int q = __float2int_rz(__int2float_rn(x) * reciprocal);
	const int r = x - q * d;
	q += (r >= d) - (r < 0);
	return q;
}

SGL_DEVICE const bf16_t* gate_row(const Params& p, int token, int head) {
	return p.qkv + token * kQkvWidth + kGateOffset + head * kHeadDim;
}

SGL_DEVICE float normalize_head(const Params& p, float (&values)[8], float denominator) {
	const float inverse = denominator > 0.f ? __fdividef(1.f, denominator) : 0.f;
	float squares = 0.f;
#pragma unroll
	for (int e = 0; e < 8; ++e) {
		values[e] *= inverse;
		squares += values[e] * values[e];
	}
	return rsqrtf(octet_sum(squares) * (1.f / kHeadDim) + p.out_norm_eps);
}
SGL_DEVICE void sigmoid_gates(const uint4& gate_bits, float (&gates)[8]) {
	unpack_bf16x8(gate_bits, gates);
#pragma unroll
	for (int e = 0; e < 8; ++e)
		gates[e] = sigmoid(gates[e]);
}
SGL_DEVICE uint4 pack_gated(const float (&values)[8], float rms_factor, const float (&gates)[8]) {
	uint4 packed;
	uint32_t* words = reinterpret_cast<uint32_t*>(&packed);
#pragma unroll
	for (int e = 0; e < 4; ++e) {
		const bf16x2_t pair = __floats2bfloat162_rn(
				values[2 * e] * rms_factor * gates[2 * e], values[2 * e + 1] * rms_factor * gates[2 * e + 1]);
		words[e] = *reinterpret_cast<const uint32_t*>(&pair);
	}
	return packed;
}

template <int kCopies>
SGL_DEVICE void reduce_partial_copies(
		const Params& p, int group, int query, int head, int part, float (&numerator)[8], float& denominator) {
	static_assert(kCopies == 1 || kCopies == 8);
	float4 a[kCopies], b[kCopies];
	float d[kCopies];
	const auto values_at = [&](int copy) {
		const int row = ((group + copy) * kQueryTokens + query) * kQueryHeads + head;
		return reinterpret_cast<float4*>(p.partial_values + row * kHeadDim + part * 8);
	};
	const auto denominator_at = [&](int copy) {
		return p.partial_denominators + ((group + copy) * kQueryTokens + query) * kQueryHeads + head;
	};
#pragma unroll
	for (int c = 0; c < kCopies; ++c) {
		a[c] = __ldcg(values_at(c));
		b[c] = __ldcg(values_at(c) + 1);
		d[c] = __ldcg(denominator_at(c));
	}
#pragma unroll
	for (int c = 0; c < kCopies; ++c) {
		numerator[0] += a[c].x;
		numerator[1] += a[c].y;
		numerator[2] += a[c].z;
		numerator[3] += a[c].w;
		numerator[4] += b[c].x;
		numerator[5] += b[c].y;
		numerator[6] += b[c].z;
		numerator[7] += b[c].w;
		denominator += d[c];
		values_at(c)[0] = make_float4(0.f, 0.f, 0.f, 0.f);
		values_at(c)[1] = make_float4(0.f, 0.f, 0.f, 0.f);
		if (part == 0) *denominator_at(c) = 0.f;
	}
}

// Per-request merge: once arrivals (in keys) cover the request, its CTAs share the 128 (query, head) rows.
template <class Config>
SGL_DEVICE void cooperative_finalize(
		const Params& p, int request, int key_begin, int key_end, int key_count, int split_keys, int epoch) {
	const int tid = threadIdx.x;
	int active_splits = div_floor(key_count + split_keys - 1, split_keys);
	int rows_per_cta = div_floor(kQueryTokens * kQueryHeads + active_splits - 1, active_splits);
	asm volatile("" : "+r"(active_splits), "+r"(rows_per_cta));
	if (tid == 0) {
		int* arrivals = p.counters + ((epoch & 1) ? kArrivalsOdd : kArrivalsEven) + request;
		const int mine = key_end - key_begin;
		if (atomic_add_acq_rel(arrivals, mine) + mine == key_count) {
			p.counters[((epoch & 1) ? kArrivalsEven : kArrivalsOdd) + request] = 0;
			p.counters[kEpochs + request] = epoch + 1;
		} else {
			wait_counter(arrivals, key_count);
		}
	}
	__syncthreads();
	const int row_begin = static_cast<int>(blockIdx.x) * rows_per_cta;
	const int row_end = min(kQueryTokens * kQueryHeads, row_begin + rows_per_cta);
	const int part = tid & 7;
	for (int row_base = row_begin; row_base < row_end; row_base += kConsumerThreads / 8) {
		const int row = row_base + (tid >> 3);
		const bool active = row < row_end;
		const int query = active ? row >> 4 : 0, head = active ? row & 15 : 0;
		const int token = request * kQueryTokens + query;
		float values[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
		float denominator = 0.f;
		uint4 gate = make_uint4(0, 0, 0, 0);
		if (active) {
			gate = *reinterpret_cast<const uint4*>(gate_row(p, token, head) + part * 8);
			reduce_partial_copies<Config::copies>(p, request * Config::copies, query, head, part, values, denominator);
		}
		const float rms_factor = normalize_head(p, values, denominator);
		float gates[8];
		sigmoid_gates(gate, gates);
		const uint4 packed = pack_gated(values, rms_factor, gates);
		if (active) *reinterpret_cast<uint4*>(p.out + token * kOutWidth + head * kHeadDim + part * 8) = packed;
	}
}

__device__ __noinline__ bool
patch_new_rows(SharedState* shared, int tile, int stage, int key_begin, int sequence_length, int key_end, int tid) {
	const int tile_begin = key_begin + tile * kTile;
	const int lo = max(tile_begin, sequence_length), hi = min(tile_begin + kTile, key_end);
	if (lo < hi) {
		for (int e = tid; e < (hi - lo) * 8; e += kConsumerThreads) {
			const int position = lo + (e >> 3), chunk = e & 7, row = position - tile_begin;
			const int offset = stage * kStageBytes + row * kRowBytes + ((chunk ^ (row & 7)) << 4);
			const int source = (position - sequence_length) * kRowBytes + chunk * 16;
			copy_new_row(*shared, offset, source);
		}
		fence_proxy_async();
	}
	return lo < hi;
}

// Flat producers: gather each tile's cache rows into the stage ring; consumers patch in the new rows.
SGL_DEVICE void produce_segment(
		const Params& p, SharedState& shared, int request_arg, int key_begin_arg, int key_end_arg, int sequence_length) {
	constexpr int kRows = kTile / (kProducerThreads / 8);
	const int request = warp_uniform(request_arg), key_begin = warp_uniform(key_begin_arg);
	const int key_end = warp_uniform(key_end_arg);
	__syncthreads();
	const int q = static_cast<int>(threadIdx.x) - kConsumerThreads;
	const int chunk = q & 7, row0 = 4 * (q >> 3);
	const int* pages = p.page_table + request * p.page_table_columns;
	const int cache_end = min(key_end, warp_uniform(sequence_length));
	const int tile_count = (key_end - key_begin + kTile - 1) / kTile;
	const uint32_t column = static_cast<uint32_t>(chunk * 16);
	const uint32_t first_offset = row0 * kRowBytes + ((chunk ^ (row0 & 7)) << 4);
	const auto stage_offset = [&](int k) { return first_offset ^ (k * 144u); };
	const auto load_pages = [&](int tile, int* dst) {
		const int first = key_begin + tile * kTile + row0;
		if ((p.page_table_columns & 3) == 0 && tile < tile_count && key_begin + tile * kTile + kTile <= cache_end) {
			const int4 four = __ldg(reinterpret_cast<const int4*>(pages + first));
			dst[0] = four.x;
			dst[1] = four.y;
			dst[2] = four.z;
			dst[3] = four.w;
			return;
		}
#pragma unroll
		for (int k = 0; k < kRows; ++k)
			dst[k] = (tile < tile_count && first + k < cache_end) ? __ldg(pages + first + k) : 0;
	};
	int page[kRows];
	load_pages(0, page);
	for (int tile = 0; tile < tile_count; ++tile) {
		const int stage = tile % kStages;
		int next_page[kRows];
		load_pages(tile + 1, next_page);
		if (tile >= kStages) mbar_wait(&shared.stage_consumed[stage], ((tile / kStages) - 1) & 1);
		const auto copy_rows = [&](uint32_t stage_address, const uint8_t* cache) {
			if (key_begin + tile * kTile + kTile <= cache_end) {
#pragma unroll
				for (int k = 0; k < kRows; ++k)
					cp_async16(stage_address + stage_offset(k), cache + ((static_cast<uint32_t>(page[k]) << 7) + column), 16);
				return;
			}
			// Rows past key_end are zero-filled: masked out of S, but V must stay finite.
#pragma unroll
			for (int k = 0; k < kRows; ++k) {
				const int position = key_begin + tile * kTile + row0 + k;
				if (position < cache_end) {
					cp_async16(stage_address + stage_offset(k), cache + ((static_cast<uint32_t>(page[k]) << 7) + column), 16);
				} else if (position >= key_end) {
					cp_async16(stage_address + stage_offset(k), cache, 0);
				}
			}
		};
		copy_rows(smem_u32(shared.keys + stage * kStageBytes), p.k_cache);
		cp_async_mbar_arrive(&shared.keys_ready[stage]);
		copy_rows(smem_u32(shared.values + stage * kStageBytes), p.v_cache);
		cp_async_mbar_arrive(&shared.stage_ready[stage]);
#pragma unroll
		for (int k = 0; k < kRows; ++k)
			page[k] = next_page[k];
	}
	cp_wait<0>();
	__syncthreads();
}

// Consumers of keys [key_begin, key_end) of one request: norm/RoPE, FP8 cache store, QK / softmax / PV, partials.
template <class Config>
SGL_DEVICE void attend_segment(
		const typename Config::ParamsT& p,
		SharedState& shared,
		int request_arg,
		int page_request_arg,
		bool first,
		int key_begin_arg,
		int key_end_arg,
		int sequence_length_arg,
		int new_base_arg,
		int key_count_arg,
		int partial_copy_arg,
		int split_keys_arg) {
	constexpr bool kFlat = Config::flat;
	constexpr int kIndexSlots = 2 * kStages;
	const int request = warp_uniform(request_arg), key_begin = warp_uniform(key_begin_arg);
	const int key_end = warp_uniform(key_end_arg), sequence_length = warp_uniform(sequence_length_arg);
	const int key_count = warp_uniform(key_count_arg), partial_copy = warp_uniform(partial_copy_arg);
	const int split_keys = warp_uniform(split_keys_arg);
	// New rows (stored by this launch, not read from the cache) are positions [new_base, sequence_length + 8).
	const int new_base = warp_uniform(new_base_arg), page_request = warp_uniform(page_request_arg);
	const int new_count = sequence_length + kQueryTokens - new_base;
	const int new_first_token = request * kQueryTokens + kQueryTokens - new_count;
	const int rope_offset = sequence_length - new_base;
	const int window = kFlat ? 0 : p.window;
	const int tid = threadIdx.x, lane = tid & 31, warp = warp_uniform(tid >> 5);
	const int quad = lane >> 2, lane_in_quad = lane & 3;
	const int tile_count = Config::one_tile ? 1 : (key_end - key_begin + kTile - 1) / kTile;
	const bool has_new = key_end > new_base;
	const bool apply_rope = p.cos_sin != nullptr;
	const int part = tid & 7;

	if constexpr (kFlat) {
		if (tid == 0) {
			for (int stage = 0; stage < kStages; ++stage) {
				mbar_init(&shared.stage_ready[stage], kProducerThreads);
				mbar_init(&shared.keys_ready[stage], kProducerThreads);
				mbar_init(&shared.stage_consumed[stage], kConsumerThreads);
			}
			mbar_fence_init();
		}
		__syncthreads();
	}

	constexpr int kRowsPerPass = kConsumerThreads / 8;
	const int row0 = tid >> 3;
	const int* pages = p.page_table + page_request * p.page_table_columns;
	const auto issue_page_indices = [&](int tile) {
		const int row = tid >> 1;
		if ((tid & 1) == 0 && row < kTile && tile < tile_count) {
			const int position = key_begin + tile * kTile + row;
			if (position < key_end && position < new_base)
				cp_async4(smem_u32(&shared.page_indices[(tile % kIndexSlots) * kTile + row]), pages + position);
		}
	};
	const auto issue_tile = [&](int tile, bool with_new) {
		const int stage = tile % kStages;
		const int* indices = &shared.page_indices[(tile % kIndexSlots) * kTile];
		if (with_new && key_begin + tile * kTile + kTile <= min(key_end, new_base)) {
#pragma unroll
			for (int k = 0; k < kTile / kRowsPerPass; ++k) {
				const int row = row0 + kRowsPerPass * k;
				const uint32_t offset = stage * kStageBytes + row * kRowBytes + ((part ^ (row & 7)) << 4);
				const uint32_t source = (static_cast<uint32_t>(indices[row]) << 7) + static_cast<uint32_t>(part * 16);
				cp_async16(smem_u32(shared.keys) + offset, p.k_cache + source, 16);
				cp_async16(smem_u32(shared.values) + offset, p.v_cache + source, 16);
			}
			return;
		}
		bool stored_new = false;
#pragma unroll
		for (int k = 0; k < kTile / kRowsPerPass; ++k) {
			const int row = row0 + kRowsPerPass * k;
			const int position = key_begin + tile * kTile + row;
			const int offset = stage * kStageBytes + row * kRowBytes + ((part ^ (row & 7)) << 4);
			if (position < key_end && position < new_base) {
				const uint32_t source = (static_cast<uint32_t>(indices[row]) << 7) + static_cast<uint32_t>(part * 16);
				cp_async16(smem_u32(shared.keys + offset), p.k_cache + source, 16);
				cp_async16(smem_u32(shared.values + offset), p.v_cache + source, 16);
			} else if (position < key_end) {
				if (with_new) {
					const int source = (position - new_base) * kRowBytes + part * 16;
					copy_new_row(shared, offset, source);
					stored_new = true;
				}
			} else {  // past the range: masked out of S, but V must stay finite
				*reinterpret_cast<uint4*>(shared.keys + offset) = make_uint4(0, 0, 0, 0);
				*reinterpret_cast<uint4*>(shared.values + offset) = make_uint4(0, 0, 0, 0);
			}
		}
		if (stored_new) fence_proxy_async();
	};

	if constexpr (!kFlat) {
#pragma unroll
		for (int tile = 0; tile < kStages - 1; ++tile)
			issue_page_indices(tile);
	}
	cp_commit();

	device::PDLWaitPrimary<true>();
	static_assert(kQueryTokens * kQueryHeads * 8 % kConsumerThreads == 0);  // whole passes, no bound check
#pragma unroll
	for (int e0 = 0; e0 < kQueryTokens * kQueryHeads * 8; e0 += kConsumerThreads) {
		const int e = e0 + tid, row = e >> 3, chunk = e & 7;
		cp_async16(
				smem_u32(shared.query_storage + row * 128 + chunk * 16),
				p.qkv + (request * kQueryTokens + (row >> 4)) * kQkvWidth + (row & 15) * kHeadDim + chunk * 8,
				16);
	}
	if (has_new) {
		// Row r of a kind: new row r >> 1, KV head r & 1.
		for (int e = tid; e < 4 * new_count * 8; e += kConsumerThreads) {
			const int row = e >> 3, chunk = e & 7;
			const int is_value = row >= 2 * new_count, r = row - is_value * 2 * new_count;
			cp_async16(
					smem_u32(&shared.raw_new_kv[(is_value * 2 * kMaxNewRows + r) * kHeadDim + chunk * 8]),
					p.qkv + (new_first_token + (r >> 1)) * kQkvWidth + kKeyOffset + is_value * 128 + (r & 1) * kHeadDim +
							chunk * 8,
					16);
		}
	}
	if (apply_rope && tid < new_count * 16) {
		const int row = tid >> 4, chunk = tid & 15;
		float* dst = chunk < 8 ? &shared.rope_cos[row * 32 + chunk * 4] : &shared.rope_sin[row * 32 + (chunk - 8) * 4];
		int depth = row;
		if constexpr (Config::tree) depth = __ldg(p.tree_depth + page_request * Config::tree_rows + row);
		cp_async16(smem_u32(dst), p.cos_sin + (new_base + depth) * 64 + chunk * 4, 16);
	}
	if (!kFlat && tid == 10) {
		cp_async4(smem_u32(&shared.barrier_epoch), p.counters + kEpochs + request);
	} else if (tid >= 16 && tid < 16 + kQueryTokens) {
		cp_async8(smem_u32(&shared.new_cache_rows[tid - 16]), p.cache_loc + request * kQueryTokens + (tid - 16));
	}
	cp_commit();
	if (first) {
		if (tid < kQueryTokens * kQueryHeads) {
			asm volatile("prefetch.global.L2 [%0];" ::"l"(gate_row(p, request * kQueryTokens + (tid >> 4), tid & 15)));
		}
	}

	if constexpr (kFlat) {
		cp_wait<0>();
		consumer_sync<true>();
	} else {
		cp_wait<1>();
		__syncthreads();
		if constexpr (Config::one_tile) {
			const int cache_end = min(key_end, new_base);
#pragma unroll
			for (int k = 0; k < kTile / kRowsPerPass; ++k) {
				const int row = row0 + kRowsPerPass * k;
				const uint32_t offset = row * kRowBytes + ((part ^ (row & 7)) << 4);
				const int position = key_begin + row;
				const bool cached = position < cache_end;
				const bool issue = cached || position >= key_end;
				const uint32_t source = (static_cast<uint32_t>(shared.page_indices[row]) << 7) + part * 16;
				cp_async16_pred(smem_u32(shared.keys) + offset, p.k_cache + source, cached ? 16 : 0, issue);
				cp_async16_pred(smem_u32(shared.values) + offset, p.v_cache + source, cached ? 16 : 0, issue);
			}
#pragma unroll
			for (int k = 0; k < kStages - 1; ++k)
				cp_commit();
		} else {
#pragma unroll
			for (int k = 0; k < kStages - 1; ++k) {
				if (k < tile_count) issue_tile(k, false);
				issue_page_indices(k + kStages - 1);
				cp_commit();
			}
		}
		cp_wait<kStages - 1>();
		__syncthreads();
	}

	// q: normalize, round to bf16, rotate, round to bf16.
	const auto normalize_rotate = [&](float* x, int count, float sum_of_squares, int query, int first_pair) {
		const float r = rsqrtf(sum_of_squares * (1.f / kHeadDim) + p.qk_norm_eps);
#pragma unroll
		for (int e = 0; e < count; ++e)
			x[e] = round_bf16(x[e] * r);
		if (apply_rope) {
#pragma unroll
			for (int e = 0; e < count / 2; ++e) {
				const float c = shared.rope_cos[query * 32 + first_pair + e], s = shared.rope_sin[query * 32 + first_pair + e];
				const float a0 = x[2 * e], a1 = x[2 * e + 1];
				x[2 * e] = round_bf16(a0 * c - a1 * s);
				x[2 * e + 1] = round_bf16(a0 * s + a1 * c);
			}
		}
	};
	if constexpr (!kFlat) {
		const int quarter = tid & 3;
#pragma unroll
		for (int pass = 0; pass < kQueryTokens * kQueryHeads / (kConsumerThreads / 4); ++pass) {
			const int row = pass * (kConsumerThreads / 4) + (tid >> 2);
			const int query = row >> 4, head = row & 15;
			float x[16];
			unpack_bf16x8(*reinterpret_cast<const uint4*>(shared.query_storage + row * 128 + quarter * 32), x);
			unpack_bf16x8(*reinterpret_cast<const uint4*>(shared.query_storage + row * 128 + quarter * 32 + 16), x + 8);
			float squares = 0.f;
#pragma unroll
			for (int e = 0; e < 16; ++e)
				squares += x[e] * x[e];
			normalize_rotate(x, 16, quad_sum(squares), query + rope_offset, quarter * 8);
			const int m_row = query * 8 + (head & 7);
			*reinterpret_cast<uint4*>(
					shared.fp8_queries + (head >> 3) * 4096 + m_row * 64 + ((quarter ^ ((m_row >> 1) & 3)) << 4)) =
					make_uint4(
							pack_e4m3(x[0], x[1], x[2], x[3]),
							pack_e4m3(x[4], x[5], x[6], x[7]),
							pack_e4m3(x[8], x[9], x[10], x[11]),
							pack_e4m3(x[12], x[13], x[14], x[15]));
		}
		fence_proxy_async();
	} else {
		// Eight threads per row; the bf16 values go back in place as fp16 (exact) and are packed
		// to E4M3 below by the threads that own the WGMMA fragments.
#pragma unroll
		for (int pass = 0; pass < kQueryTokens * kQueryHeads / kRowsPerPass; ++pass) {
			const int row = pass * kRowsPerPass + (tid >> 3);
			float x[8];
			unpack_bf16x8(*reinterpret_cast<const uint4*>(shared.query_storage + row * 128 + part * 16), x);
			float squares = 0.f;
#pragma unroll
			for (int e = 0; e < 8; ++e)
				squares += x[e] * x[e];
			normalize_rotate(x, 8, octet_sum(squares), (row >> 4) + rope_offset, part * 4);
			*reinterpret_cast<uint4*>(shared.query_storage + row * 128 + part * 16) =
					make_uint4(pack_half2(x[0], x[1]), pack_half2(x[2], x[3]), pack_half2(x[4], x[5]), pack_half2(x[6], x[7]));
		}
	}

	// New rows: k like q, v as is; both to E4M3, into shared memory and into the cache.
	if (has_new) {
		for (int row = tid >> 3; row < 4 * new_count; row += kConsumerThreads / 8) {
			const bool is_key = row < 2 * new_count;
			const int r = is_key ? row : row - 2 * new_count, n = r >> 1, kv_head = r & 1;
			float x[8];
			unpack_bf16x8(
					*reinterpret_cast<const uint4*>(&shared.raw_new_kv[((is_key ? 0 : 2 * kMaxNewRows) + r) * kHeadDim + part * 8]),
					x);
			float squares = 0.f;
#pragma unroll
			for (int e = 0; e < 8; ++e)
				squares += x[e] * x[e];
			squares = octet_sum(squares);
			if (is_key) normalize_rotate(x, 8, squares, n, part * 4);
			const uint2 packed = make_uint2(pack_e4m3(x[0], x[1], x[2], x[3]), pack_e4m3(x[4], x[5], x[6], x[7]));
			uint8_t* staged = (is_key ? shared.new_keys : shared.new_values) + n * kRowBytes + kv_head * 64 + part * 8;
			*reinterpret_cast<uint2*>(staged) = packed;
			const int position = new_base + n;
			// Exactly one CTA owns each of this launch's rows; the other half's rows are only staged here.
			if (position >= sequence_length && position >= key_begin && position < key_end) {
				const uint32_t slot = static_cast<uint32_t>(shared.new_cache_rows[position - sequence_length]);
				uint8_t* cache = is_key ? p.k_cache : p.v_cache;
				*reinterpret_cast<uint2*>(cache + ((slot << 7) + static_cast<uint32_t>(kv_head * 64 + part * 8))) = packed;
			}
		}
	}
	consumer_sync<kFlat>();
	if (!kFlat && has_new) {
		for (int tile = 0; tile < kStages - 1 && tile < tile_count; ++tile) {
#pragma unroll
			for (int k = 0; k < kTile / kRowsPerPass; ++k) {
				const int row = row0 + kRowsPerPass * k;
				const int position = key_begin + tile * kTile + row;
				if (position >= new_base && position < key_end) {
					const int offset = (tile % kStages) * kStageBytes + row * kRowBytes + ((part ^ (row & 7)) << 4);
					const int source = (position - new_base) * kRowBytes + part * 16;
					copy_new_row(shared, offset, source);
				}
			}
		}
		fence_proxy_async();
	}

	const int kv_head = warp_uniform((warp & 7) >> 2);
	const int warp_in_head = warp_uniform(warp & 3);
	if constexpr (kFlat) {
		const int row_lo = 16 * warp_in_head + quad, row_hi = row_lo + 8;
		const auto staged_row = [&](int m_row) {
			return shared.query_storage + ((m_row >> 3) * 16 + kv_head * 8 + (m_row & 7)) * 128;
		};
#pragma unroll
		for (int dims = 0; dims < 64; dims += 16) {
			const int first_dim = dims + 4 * lane_in_quad;
			const uint2 lo = *reinterpret_cast<const uint2*>(staged_row(row_lo) + first_dim * 2);
			const uint2 hi = *reinterpret_cast<const uint2*>(staged_row(row_hi) + first_dim * 2);
			const auto fp8_at = [&](int m_row) {
				return reinterpret_cast<uint32_t*>(
						shared.fp8_queries + kv_head * 4096 + m_row * 64 + (((first_dim >> 4) ^ ((m_row >> 1) & 3)) << 4) +
						(first_dim & 15));
			};
			*fp8_at(row_lo) = pack_e4m3_from_half(lo.x, lo.y);
			*fp8_at(row_hi) = pack_e4m3_from_half(hi.x, hi.y);
		}
		fence_proxy_async();
	}

	float o[32];
#pragma unroll
	for (int e = 0; e < 32; ++e)
		o[e] = 0.f;
	reg_fence(o);
	int query_position[2], query_ancestors[2];
	int unmasked_begin = window ? max(key_begin, sequence_length + kQueryTokens - window) : key_begin;
	if constexpr (Config::tree) {
#pragma unroll
		for (int h = 0; h < 2; ++h) {
			const int row = rope_offset + 2 * warp_in_head + h;
			query_position[h] = new_base + __ldg(p.tree_depth + page_request * Config::tree_rows + row);
			query_ancestors[h] = __ldg(p.tree_ancestors + page_request * Config::tree_rows + row);
		}
		const int last = tree_half_position<Config::tree_rows>(p, page_request, rope_offset / kQueryTokens, new_base, true);
		unmasked_begin = window ? max(key_begin, last + 1 - window) : key_begin;
	}
	// A tree's earlier physical rows include siblings, even in the upper half.
	const int unmasked_end = warp_uniform(min(key_end - 1, Config::tree ? new_base - 1 : sequence_length));
	float offset_log2[2] = {0.f, 0.f};
	float p_sum[2] = {0.f, 0.f};        // this lane's sum of unrounded P
	bool first_tile = true;

	const int v_quarter = warp & 3, v_group = lane >> 2;
	const uint32_t v_select0 = (v_group >= 4) ? 0x7531u : 0x6420u, v_select1 = (v_group >= 4) ? 0x6420u : 0x7531u;
	const int v_key = 16 * v_quarter + 8 * ((lane >> 3) & 1) + (lane & 7);
	const uint32_t v_load_offset = v_key * kRowBytes + (((4 * kv_head + (lane >> 4)) ^ (lane & 7)) << 4);
	const int v_column = lane & 7, v_block = lane >> 3;
	const uint32_t v_store_offset = 1024 * (v_block >> 1) + 128 * v_column + 64 * ((v_block & 1) ^ (v_column >> 2)) +
																	((v_quarter ^ (v_column & 3)) << 4);
	uint32_t p_frag[2][4] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
	int stage = 0;
	uint32_t stage_phase = 0;
	const uint32_t q_desc_lo = warp_uniform(((smem_u32(shared.fp8_queries) + kv_head * 4096) >> 4) | 0x10000u);
	const uint32_t k_desc_lo = warp_uniform(((smem_u32(shared.keys) + kv_head * 64) >> 4) | 0x10000u);
	const uint64_t q_desc_hi = static_cast<uint64_t>((512 >> 4) | (2u << 30)) << 32;
	const uint64_t k_desc_hi = static_cast<uint64_t>((1024 >> 4) | (1u << 30)) << 32;
	uint8_t* v_transposed = shared.query_storage + kv_head * 4096;
	const uintptr_t v_transposed_flip =
			uintptr_t(shared.query_storage + kv_head * 4096) ^ uintptr_t(shared.query_storage + (2 + kv_head) * 4096);
	uint64_t v_desc = desc_swizzle64(smem_u32(shared.query_storage + kv_head * 4096));
	const uint64_t v_desc_flip = v_desc ^ desc_swizzle64(smem_u32(shared.query_storage + (2 + kv_head) * 4096));

	const int first_new_tile = sequence_length > key_begin ? (sequence_length - key_begin) / kTile : 0;
	uint32_t cached_begin = 0x7fffffffu, cached_span = 0u;
	if constexpr (kFlat) {
		const int a = (unmasked_begin - key_begin + kTile - 1) / kTile;
		const int z = min(key_end - 1, sequence_length - 1) - (kTile - 1) - key_begin;
		const int b = z >= 0 ? z / kTile : -1;
		cached_begin = warp_uniform(b >= a ? a : 0x7fffffff);
		cached_span = warp_uniform(b >= a ? b - a : 0);
	}

	const auto consume_tile = [&](int tile, auto first_tag) {
		const bool is_first = kFlat ? decltype(first_tag)::value : first_tile;
		const bool cached_tile = kFlat && (static_cast<uint32_t>(tile) - cached_begin <= cached_span);
		if constexpr (kFlat) {
			mbar_wait(&shared.keys_ready[stage], stage_phase);
			if (!cached_tile && tile >= first_new_tile) mbar_wait(&shared.stage_ready[stage], stage_phase);
			const bool patched = !cached_tile && tile >= first_new_tile &&
													 patch_new_rows(&shared, tile, stage, key_begin, sequence_length, key_end, tid);
			if (patched || tile == 0) consumer_sync<true>();
		} else {
			cp_wait<kStages - 2>();
			__syncthreads();
		}

		float s[32];
		wg_fence();
		const uint32_t k_lo = k_desc_lo + static_cast<uint32_t>(stage * (kStageBytes >> 4));
		wgmma_qk(s, q_desc_hi | q_desc_lo, k_desc_hi | k_lo, 0);
		wgmma_qk(s, q_desc_hi | (q_desc_lo + 2u), k_desc_hi | (k_lo + 2u), 1);
		wg_commit();
		if constexpr (!kFlat) {
			if (tile + kStages - 1 < tile_count) issue_tile(tile + kStages - 1, true);
			issue_page_indices(tile + 2 * kStages - 2);
			cp_commit();
		} else {
			wg_wait<1>();
			reg_fence(p_frag);
			reg_fence(o);
			mbar_wait(&shared.stage_ready[stage], stage_phase);
		}

		const uint32_t v_stage = smem_u32(shared.values) + stage * kStageBytes;
#pragma unroll
		for (int half = 0; half < 2; ++half) {
			uint32_t r0, r1, r2, r3;
			ldmatrix_x4_trans(v_stage + (half ? (v_load_offset ^ 32u) : v_load_offset), r0, r1, r2, r3);
			stmatrix_x4(
					smem_u32(v_transposed) + v_store_offset + 2048 * half,
					byte_permute(r0, r1, v_select0),
					byte_permute(r0, r1, v_select1),
					byte_permute(r2, r3, v_select0),
					byte_permute(r2, r3, v_select1));
		}
		wg_wait<0>();
		reg_fence(s);
		reg_fence(p_frag);
		if constexpr (kFlat) mbar_arrive(&shared.stage_consumed[stage]);

		const int tile_begin = key_begin + tile * kTile;
		if (!cached_tile && !(tile_begin >= unmasked_begin && tile_begin + kTile - 1 <= unmasked_end)) {
#pragma unroll
			for (int half = 0; half < 2; ++half) {
				const int position = Config::tree ? query_position[half] : sequence_length + 2 * warp_in_head + half;
				const int visible_begin = window ? max(key_begin, position - window + 1) : key_begin;
				const int visible_end = min(key_end - 1, position);
#pragma unroll
				for (int n = 0; n < 8; ++n)
#pragma unroll
					for (int e = 0; e < 2; ++e) {
						const int key = tile_begin + 8 * n + 2 * lane_in_quad + e;
						bool visible = key >= visible_begin && key <= visible_end;
						if constexpr (Config::tree)
							visible = tree_key_visible(p.tree_depth + page_request * Config::tree_rows, query_ancestors[half],
									position, new_base, key, key_end, window);
						if (!visible) s[4 * n + 2 * half + e] = -INFINITY;
					}
			}
		}
		float max_lo = -INFINITY, max_hi = -INFINITY;
#pragma unroll
		for (int n = 0; n < 8; ++n) {
			max_lo = fmaxf(max_lo, fmaxf(s[4 * n], s[4 * n + 1]));
			max_hi = fmaxf(max_hi, fmaxf(s[4 * n + 2], s[4 * n + 3]));
		}
		max_lo *= p.scale_log2;
		max_hi *= p.scale_log2;
		// offset = row max - 8, so P <= 2^8 fits E4M3 (max 448); it moves when a max exceeds it by more than 8.
		if (is_first) {
			max_lo = quad_max(max_lo);
			max_hi = quad_max(max_hi);
			offset_log2[0] = (max_lo == -INFINITY) ? 0.f : max_lo - 8.f;
			offset_log2[1] = (max_hi == -INFINITY) ? 0.f : max_hi - 8.f;
			if constexpr (!kFlat) first_tile = false;
		} else if (__any_sync(0xffffffffu, max_lo > offset_log2[0] + 8.f || max_hi > offset_log2[1] + 8.f)) {
			// A row's max rose: move its offset and rescale what was accumulated under the old one.
			max_lo = quad_max(max_lo);
			max_hi = quad_max(max_hi);
			const float new_lo = fmaxf(max_lo - 8.f, offset_log2[0]), new_hi = fmaxf(max_hi - 8.f, offset_log2[1]);
			const float scale_lo = exp2_fast(offset_log2[0] - new_lo), scale_hi = exp2_fast(offset_log2[1] - new_hi);
#pragma unroll
			for (int t = 0; t < 8; ++t) {
				o[4 * t] *= scale_lo;
				o[4 * t + 1] *= scale_lo;
				o[4 * t + 2] *= scale_hi;
				o[4 * t + 3] *= scale_hi;
			}
			p_sum[0] *= scale_lo;
			p_sum[1] *= scale_hi;
			offset_log2[0] = new_lo;
			offset_log2[1] = new_hi;
		}
		const float offset_lo = offset_log2[0], offset_hi = offset_log2[1];
		float tile_sum[2] = {0.f, 0.f};
		const auto probability = [&](float score, float offset) { return exp2_fast(fmaf(score, p.scale_log2, -offset)); };
		const auto pack_half_tile = [&](int k_step) {
			const float* sv = s + 16 * k_step;
			p_frag[k_step][0] = pack_e4m3_sum(
					probability(sv[0], offset_lo),
					probability(sv[1], offset_lo),
					probability(sv[4], offset_lo),
					probability(sv[5], offset_lo),
					tile_sum[0]);
			p_frag[k_step][1] = pack_e4m3_sum(
					probability(sv[2], offset_hi),
					probability(sv[3], offset_hi),
					probability(sv[6], offset_hi),
					probability(sv[7], offset_hi),
					tile_sum[1]);
			p_frag[k_step][2] = pack_e4m3_sum(
					probability(sv[8], offset_lo),
					probability(sv[9], offset_lo),
					probability(sv[12], offset_lo),
					probability(sv[13], offset_lo),
					tile_sum[0]);
			p_frag[k_step][3] = pack_e4m3_sum(
					probability(sv[10], offset_hi),
					probability(sv[11], offset_hi),
					probability(sv[14], offset_hi),
					probability(sv[15], offset_hi),
					tile_sum[1]);
		};
		// Every warp's part of V^T must be written and visible to the async proxy before the PV.
		const auto v_ready = [&]() {
			fence_proxy_async();
			warpgroup_sync(kv_head);
		};
		if constexpr (kFlat) {
			pack_half_tile(0);
			pack_half_tile(1);
			reg_fence(o);
			reg_fence(p_frag);
			v_ready();
			wg_fence();
			wgmma_pv(o, p_frag[0], v_desc);
			wgmma_pv(o, p_frag[1], v_desc + 2);
			wg_commit();
		} else {
#pragma unroll
			for (int k_step = 0; k_step < 2; ++k_step) {
				pack_half_tile(k_step);
				if (k_step == 0) {
					v_ready();
					reg_fence(o);
				}
#pragma unroll
				for (int e = 0; e < 4; ++e)
					reg_fence(p_frag[k_step][e]);
				wg_fence();
				wgmma_pv(o, p_frag[k_step], v_desc + 2 * k_step);
				wg_commit();
			}
		}
		p_sum[0] += tile_sum[0];
		p_sum[1] += tile_sum[1];
		wg_wait<0>();
		reg_fence(o);
		reg_fence(p_frag);

		if (++stage == kStages) {
			stage = 0;
			stage_phase ^= 1u;
		}
		v_transposed = reinterpret_cast<uint8_t*>(reinterpret_cast<uintptr_t>(v_transposed) ^ v_transposed_flip);
		v_desc ^= v_desc_flip;
	};
	if constexpr (kFlat) {
		if (tile_count > 0) consume_tile(0, std::true_type{});
#pragma unroll 2
		for (int tile = 1; tile < tile_count; ++tile)
			consume_tile(tile, std::false_type{});
		first_tile = tile_count == 0;
	} else {
#pragma unroll 2
		for (int tile = 0; tile < tile_count; ++tile)
			consume_tile(tile, std::false_type{});
	}

	device::PDLTriggerSecondary<true>();
	wg_wait<0>();
	reg_fence(p_frag);
	reg_fence(o);

	// Publish the partials in absolute scale (numerator and denominator times exp2(offset)).
	const int group = request * Config::copies + partial_copy;
#pragma unroll
	for (int half = 0; half < 2; ++half) {
		const int query = 2 * warp_in_head + half;
		const int head = kv_head * 8 + quad;
		const float row_sum = quad_sum(p_sum[half]);
		const float scale = first_tile ? 0.f : exp2_fast(fminf(offset_log2[half], 126.f));
		const int row = (group * kQueryTokens + query) * kQueryHeads + head;
		float* values = p.partial_values + row * kHeadDim;
		const bool odd = lane_in_quad & 1;
#pragma unroll
		for (int t = 0; t < 8; t += 2) {
			const float a0 = o[4 * t + 2 * half] * scale, a1 = o[4 * t + 2 * half + 1] * scale;
			const float b0 = o[4 * (t + 1) + 2 * half] * scale, b1 = o[4 * (t + 1) + 2 * half + 1] * scale;
			const float r0 = __shfl_xor_sync(0xffffffffu, odd ? a0 : b0, 1);
			const float r1 = __shfl_xor_sync(0xffffffffu, odd ? a1 : b1, 1);
			const float sums[4] = {odd ? r0 : a0, odd ? r1 : a1, odd ? b0 : r0, odd ? b1 : r1};
			add_partial4(values + 8 * (t + (odd ? 1 : 0)) + 4 * (lane_in_quad >> 1), sums);
		}
		if (lane_in_quad == 0) red_add(p.partial_denominators + row, row_sum * scale);
	}

	__syncthreads();
	if constexpr (!kFlat) {
		cooperative_finalize<Config>(p, request, key_begin, key_end, key_count, split_keys, shared.barrier_epoch);
	}
}

SGL_DEVICE void partition_range(int index, int64_t total, int count, unsigned reciprocal, int& begin, int& end) {
	const uint64_t upper = static_cast<uint64_t>(index + 1) * static_cast<uint64_t>(total);
	if (reciprocal && upper < 0x80000000ull) {
		const unsigned hi = static_cast<unsigned>(upper), lo = hi - static_cast<unsigned>(total);
		unsigned a = __umulhi(lo, reciprocal), b = __umulhi(hi, reciprocal);
		a -= a * static_cast<unsigned>(count) > lo;
		b -= b * static_cast<unsigned>(count) > hi;
		begin = static_cast<int>(a);
		end = static_cast<int>(b);
	} else {
		begin = static_cast<int>(static_cast<int64_t>(index) * total / count);
		end = static_cast<int>(static_cast<int64_t>(index + 1) * total / count);
	}
}

template <class Config>
__global__ void __launch_bounds__(kConsumerThreads + (Config::flat ? kProducerThreads : 0), 2)
		verify_attention_kernel(const __grid_constant__ typename Config::ParamsT p) {
	extern __shared__ __align__(1024) uint8_t shared_raw[];
	SharedState& shared =
			*reinterpret_cast<SharedState*>(shared_raw + ((1024u - (smem_u32(shared_raw) & 1023u)) & 1023u));
	if constexpr (!Config::flat) {
		const int split = blockIdx.x, request = blockIdx.y;
		const int page_request = p.halves == 2 ? request >> 1 : request, half = request - page_request * p.halves;
		const int block_base = __ldg(p.cache_seqlens + page_request) - kQueryTokens * p.halves;
		const int sequence_length = max(block_base + half * kQueryTokens, 0);
		int first_position = sequence_length;
		if constexpr (Config::tree)
			first_position = tree_half_position<Config::tree_rows>(p, page_request, half, max(block_base, 0), false);
		const int window_begin = p.window ? max(0, first_position + 1 - p.window) : 0;
		const int key_count = sequence_length + kQueryTokens - window_begin;
		// Splits hold whole tiles: ceil(tiles / split_count) each.
		const int rounded_tiles = ((key_count + kTile - 1) >> 6) + p.split_count - 1;
		const int split_keys =
				(p.split_reciprocal ? static_cast<int>(__umulhi(static_cast<unsigned>(rounded_tiles), p.split_reciprocal))
														: rounded_tiles)
				<< 6;
		const int key_begin = window_begin + split * split_keys;
		const int key_end = min(sequence_length + kQueryTokens, key_begin + split_keys);
		if (key_begin >= key_end) return;
		attend_segment<Config>(
				p,
				shared,
				request,
				page_request,
				split == 0,
				key_begin,
				key_end,
				sequence_length,
				max(block_base, 0),
				key_count,
				split % Config::copies,
				split_keys);
	} else {
		const int batch = p.batch;
		// Warp 0, a lane per request: this CTA's share of all requests' keys and the request ranges it touches.
		if (threadIdx.x < 32) {
			const int lane = threadIdx.x;
			const int sequence_length = lane < batch ? cached_before_block(p, lane) : 0;
			const int keys = lane < batch ? sequence_length + kQueryTokens : 0;
			int prefix_end = keys;
#pragma unroll
			for (int o = 1; o < 32; o <<= 1) {
				const int t = __shfl_up_sync(0xffffffffu, prefix_end, o);
				if (lane >= o) prefix_end += t;
			}
			const int prefix_begin = prefix_end - keys;
			const int64_t virtual_total = static_cast<int64_t>(__shfl_sync(0xffffffffu, prefix_end, 31)) +
																		static_cast<int64_t>(batch - 1) * kRequestGapKeys;
			int key_begin, key_end;
			partition_range(blockIdx.x, virtual_total, gridDim.x, p.split_reciprocal, key_begin, key_end);
			const int virtual_begin = prefix_begin + lane * kRequestGapKeys;
			const unsigned before_begin = __ballot_sync(0xffffffffu, lane < batch && virtual_begin <= key_begin);
			const unsigned before_end = __ballot_sync(0xffffffffu, lane < batch && virtual_begin <= key_end);
			const int begin_request = 31 - __clz(before_begin), end_request = 31 - __clz(before_end);
			const int begin_request_end = __shfl_sync(0xffffffffu, prefix_end, begin_request);
			const int end_request_end = __shfl_sync(0xffffffffu, prefix_end, end_request);
			const int begin_request_begin = __shfl_sync(0xffffffffu, prefix_begin, begin_request);
			const int end_request_begin = __shfl_sync(0xffffffffu, prefix_begin, end_request);
			key_begin = min(key_begin - begin_request * kRequestGapKeys, begin_request_end);
			key_end = min(key_end - end_request * kRequestGapKeys, end_request_end);
			// Snap boundaries to the request's tile grid, so tiles before its new rows are whole cache tiles.
			if (key_begin < begin_request_end) key_begin = begin_request_begin + ((key_begin - begin_request_begin) & -64);
			if (key_end < end_request_end) key_end = end_request_begin + ((key_end - end_request_begin) & -64);
			const bool intersects = lane < batch && prefix_end > key_begin && prefix_begin < key_end;
			const unsigned intersecting = __ballot_sync(0xffffffffu, intersects);
			if (intersects) {
				KeySegment& segment = shared.segments[__popc(intersecting & ((1u << lane) - 1u))];
				segment.request = lane;
				segment.begin = max(key_begin, prefix_begin) - prefix_begin;
				segment.end = min(key_end, prefix_end) - prefix_begin;
			}
			if (lane == 0) shared.segment_count = __popc(intersecting);
			if (intersecting != 0u) {
				const int first_request = __ffs(intersecting) - 1;
				const int first_length = __shfl_sync(0xffffffffu, sequence_length, first_request);
				const int first_begin = __shfl_sync(0xffffffffu, prefix_begin, first_request);
				const int first_end = __shfl_sync(0xffffffffu, prefix_end, first_request);
				const int prefetch_begin = max(key_begin, first_begin) - first_begin;
				const int prefetch_end =
						min(min(min(key_end, first_end) - first_begin, first_length), prefetch_begin + kStages * kTile);
				if (prefetch_end > prefetch_begin) {
					const int64_t row = static_cast<int64_t>(first_request) * p.page_table_columns;
					const int64_t first_line = (row + prefetch_begin) >> 5, last_line = (row + prefetch_end - 1) >> 5;
					if (first_line + lane <= last_line)
						asm volatile("prefetch.global.L2 [%0];" ::"l"(p.page_table + ((first_line + lane) << 5)));
				}
			}
		}
		__syncthreads();
		const int segment_count = shared.segment_count;
		if (segment_count == 0) return;
		const auto for_each_segment = [&](auto&& role) {
#pragma unroll 1
			for (int index = 0; index < segment_count; ++index) {
				const KeySegment segment = shared.segments[index];
				if (segment.begin < segment.end) role(segment, cached_before_block(p, segment.request));
			}
		};
		if (threadIdx.x >= kConsumerThreads) {
			asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(kProducerRegisters));
			for_each_segment([&](const KeySegment& segment, int sequence_length) {
				produce_segment(p, shared, segment.request, segment.begin, segment.end, sequence_length);
			});
		} else {
			asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(kFlatConsumerRegisters));
			for_each_segment([&](const KeySegment& segment, int sequence_length) {
				const int key_count = sequence_length + kQueryTokens;
				attend_segment<Config>(
						p,
						shared,
						segment.request,
						segment.request,
						segment.begin == 0,
						segment.begin,
						segment.end,
						sequence_length,
						sequence_length,
						key_count,
						0,
						0);
			});
		}
	}
}

// Flat second launch: one CTA per query row, eight lanes per head.
__global__ void __launch_bounds__(128) verify_attention_finalize_kernel(const __grid_constant__ Params p) {
	const int tid = threadIdx.x, part = tid & 7, head = tid >> 3;
	const int token = blockIdx.x;
	float gates[8];
	sigmoid_gates(*reinterpret_cast<const uint4*>(gate_row(p, token, head) + part * 8), gates);
#pragma unroll
	for (int e = 0; e < 8; ++e)
		reg_fence(gates[e]);
	device::PDLWaitPrimary<true>();
	float values[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, denominator = 0.f;
	reduce_partial_copies<1>(p, token >> 3, token & 7, head, part, values, denominator);
	const float rms_factor = normalize_head(p, values, denominator);
	*reinterpret_cast<uint4*>(p.out + token * kOutWidth + head * kHeadDim + part * 8) =
			pack_gated(values, rms_factor, gates);
}

template <class Config>
void launch(const typename Config::ParamsT& p, DLDevice device, bool use_pdl) {
	using namespace host;
	constexpr std::size_t kSharedBytes = sizeof(SharedState) + 1024;
	constexpr int kThreads = kConsumerThreads + (Config::flat ? kProducerThreads : 0);
	static const bool configured = [] {
		RuntimeDeviceCheck(cudaFuncSetAttribute(
				verify_attention_kernel<Config>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kSharedBytes)));
		return true;
	}();
	(void)configured;
	const dim3 grid(p.split_count, Config::flat ? 1 : p.batch);
	LaunchKernel(grid, kThreads, device, kSharedBytes)
			.enable_pdl(use_pdl || Config::flat)(verify_attention_kernel<Config>, p);
	if constexpr (Config::flat) {
		LaunchKernel(p.batch * kQueryTokens, 128, device).enable_pdl(true)(verify_attention_finalize_kernel, p);
	}
}

template <int kRows>
void launch_tree(const TreeParams& p, DLDevice device, bool use_pdl, bool one_tile, int copies) {
	if (one_tile) launch<PerRequest<true, 1, true, kRows>>(p, device, use_pdl);
	else if (copies == 8) launch<PerRequest<false, 8, true, kRows>>(p, device, use_pdl);
	else launch<PerRequest<false, 1, true, kRows>>(p, device, use_pdl);
}

}

struct MuseSparkVerifyAttention {
	static void
	run(const tvm::ffi::TensorView qkv,                          // [T, 2304] bf16
			const tvm::ffi::TensorView cache_seqlens,
			const tvm::ffi::TensorView cache_loc,
			const tvm::ffi::TensorView k_cache,                      // [slots, 128] uint8 (E4M3)
			const tvm::ffi::TensorView v_cache,                      // [slots, 128] uint8 (E4M3)
			const tvm::ffi::TensorView page_table,
			const tvm::ffi::Optional<tvm::ffi::TensorView> cos_sin,  // [positions, 64] fp32
			const tvm::ffi::TensorView out,                          // [T, 1024] bf16
			const tvm::ffi::TensorView workspace,                    // [kWorkspaceElems] fp32
			double softmax_scale,
			double qk_norm_eps,
			double out_norm_eps,
			int64_t window,
			int64_t layout,
			int64_t splits,
			int64_t copies,
			bool use_pdl,
			int64_t halves,
			const tvm::ffi::Optional<tvm::ffi::TensorView> tree_ancestors,
			const tvm::ffi::Optional<tvm::ffi::TensorView> tree_depth) {
		using namespace host;
		using namespace muse_spark_verify_attention;

		auto T = SymbolicSize{"num_tokens"};
		auto B = SymbolicSize{"batch_size"};
		auto S = SymbolicSize{"cache_slots"};
		auto C = SymbolicSize{"page_table_columns"};
		auto W = SymbolicSize{"workspace"};
		auto device_ = SymbolicDevice{};
		device_.set_options<kDLCUDA>();

		TensorMatcher({T, kQkvWidth}).with_dtype<bf16_t>().with_device(device_).verify(qkv);
		TensorMatcher({B}).with_dtype<int32_t>().with_device(device_).verify(cache_seqlens);
		TensorMatcher({T}).with_dtype<int64_t>().with_device(device_).verify(cache_loc);
		TensorMatcher({S, kRowBytes}).with_dtype<uint8_t>().with_device(device_).verify(k_cache);
		TensorMatcher({S, kRowBytes}).with_dtype<uint8_t>().with_device(device_).verify(v_cache);
		TensorMatcher({B, C}).with_dtype<int32_t>().with_device(device_).verify(page_table);
		TensorMatcher({T, kOutWidth}).with_dtype<bf16_t>().with_device(device_).verify(out);
		TensorMatcher({W}).with_dtype<fp32_t>().with_device(device_).verify(workspace);
		const float* cos_sin_ptr = nullptr;
		if (cos_sin.has_value()) {
			auto P = SymbolicSize{"positions"};
			TensorMatcher({P, kHeadDim}).with_dtype<fp32_t>().with_device(device_).verify(cos_sin.value());
			RuntimeCheck(P.unwrap() >= C.unwrap(), "cos_sin must cover every position of the page table");
			cos_sin_ptr = static_cast<const float*>(cos_sin.value().data_ptr());
		}

		const bool tree = tree_ancestors.has_value();
		RuntimeCheck(tree == tree_depth.has_value(), "tree ancestors and depth must be supplied together");
		if (tree) {
			RuntimeCheck((halves == 1 || halves == 2) && layout != 2, "trees use per-request layouts");
			TensorMatcher({B, kQueryTokens * halves}).with_dtype<int32_t>().with_device(device_).verify(tree_ancestors.value());
			TensorMatcher({B, kQueryTokens * halves}).with_dtype<int32_t>().with_device(device_).verify(tree_depth.value());
		}
		const DLDevice device = device_.unwrap();
		const bool flat = layout == 2, one_tile = layout == 1;
		RuntimeCheck(layout >= 0 && layout <= 2, "unknown layout ", layout);
		RuntimeCheck(halves == 1 || (halves == 2 && !flat), "halves must be 1, or 2 for a per-request layout");
		const int64_t batch = B.unwrap() * halves;  // virtual requests of 8 rows
		RuntimeCheck(B.unwrap() >= 1 && T.unwrap() == batch * kQueryTokens, "expected 8 rows per request and half");
		RuntimeCheck(S.unwrap() * kRowBytes < (int64_t{1} << 32), "caches must be smaller than 4 GiB");
		RuntimeCheck(splits >= 1 && splits <= 1024 && window >= 0, "invalid split count or window");
		RuntimeCheck(
				copies == 1 || (copies == 8 && !flat && !one_tile), "partial copies must be 1, or 8 for split tiles");
		RuntimeCheck(batch * copies <= kMaxRequests, "at most ", kMaxRequests, " (request, copy) groups per launch");
		RuntimeCheck(!flat || window == 0, "the flat layout serves full attention");
		RuntimeCheck(W.unwrap() >= kWorkspaceElems, "workspace too small: need ", kWorkspaceElems, " floats");
		const int64_t max_keys = window ? std::min(window + (tree ? kQueryTokens * halves : kQueryTokens) - 1, C.unwrap()) : C.unwrap();
		RuntimeCheck(!one_tile || splits * kTile >= max_keys, "one tile per split cannot cover the keys");
		const int64_t resident = 2 * static_cast<int64_t>(runtime::get_sm_count(device.device_id));
		RuntimeCheck(flat || splits * batch <= resident, "per-request grid exceeds two CTAs per SM");

		auto* ws = static_cast<float*>(workspace.data_ptr());
		const auto params = Params{
				.qkv = static_cast<const bf16_t*>(qkv.data_ptr()),
				.cache_seqlens = static_cast<const int*>(cache_seqlens.data_ptr()),
				.cache_loc = static_cast<const int64_t*>(cache_loc.data_ptr()),
				.k_cache = static_cast<uint8_t*>(k_cache.data_ptr()),
				.v_cache = static_cast<uint8_t*>(v_cache.data_ptr()),
				.page_table = static_cast<const int*>(page_table.data_ptr()),
				.cos_sin = cos_sin_ptr,
				.out = static_cast<bf16_t*>(out.data_ptr()),
				.partial_values = ws,
				.partial_denominators = ws + kPartialValues,
				.counters = reinterpret_cast<int*>(ws + kPartialValues + kPartialRows),
				.batch = static_cast<int>(batch),
				.page_table_columns = static_cast<int>(C.unwrap()),
				.window = static_cast<int>(window),
				.halves = static_cast<int>(halves),
				.split_count = static_cast<int>(splits),
				.split_reciprocal =
						splits >= 2 ? static_cast<unsigned>(((uint64_t{1} << 32) + splits - 1) / static_cast<uint64_t>(splits))
												: 0u,
				.scale_log2 = static_cast<float>(softmax_scale * 1.4426950408889634),
				.qk_norm_eps = static_cast<float>(qk_norm_eps),
				.out_norm_eps = static_cast<float>(out_norm_eps),
		};
		// copies 8 is planned only for a lone full-attention request whose splits hold several tiles.
		if (tree) {
			const TreeParams tree_params{params, static_cast<const int*>(tree_ancestors.value().data_ptr()),
					static_cast<const int*>(tree_depth.value().data_ptr())};
			if (halves == 1) launch_tree<kQueryTokens>(tree_params, device, use_pdl, one_tile, copies);
			else launch_tree<kMaxNewRows>(tree_params, device, use_pdl, one_tile, copies);
		} else if (flat) {
			launch<Flat>(params, device, use_pdl);
		} else if (one_tile) {
			launch<PerRequest<true, 1>>(params, device, use_pdl);
		} else {
			copies == 8 ? launch<PerRequest<false, 8>>(params, device, use_pdl)
									: launch<PerRequest<false, 1>>(params, device, use_pdl);
		}
	}
};

}
