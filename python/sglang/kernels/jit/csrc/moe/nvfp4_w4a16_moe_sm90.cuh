#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/utils.cuh>
#include <tvm/ffi/container/tensor.h>
#include <cstdint>
#include <cuda_bf16.h>
#include <cutlass/arch/barrier.h>
#include <cutlass/arch/reg_reconfig.h>
#include "w4a16_sm90_helpers.cuh"
namespace sglang::nvfp4_moe_sm90 {
using namespace w4a16_sm90;
constexpr int kThreads = 256, kBlockRows = 64, kMaxRows = 256, kStageK = 64, kTokBytes = kMaxRows * kStageK * 2;
constexpr int kWordBytes = 2 * 4 * 512, kScaleBytes = 2 * 4 * 64, kU8BlockBytes = 2304, kU8ChunkUnits = 8;
struct Params {
	const __nv_bfloat16* x;
	const int32_t* w;
	const float* gs;
	const int32_t* sorted_ids;
	int32_t* expert_ids;
	const int32_t* tiles;
	int32_t* num_tiles;
	__nv_bfloat16* out;
	int64_t ldx, ldo;
	int k, n_cols, num_valid, topk;
	const int32_t* w_extra;
	const float* gs_extra;
	int num_experts;
	const int64_t* out_peers;
	int owner_routes;
	float owner_inv;
	const int32_t* ready;
};
SGL_DEVICE void cp_async_16(uint32_t dst, const void* src, bool valid) {
	asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(valid ? 16 : 0));
}
template <int kBytes>
SGL_DEVICE void cp_async_ca(uint32_t dst, const void* src) {
	asm volatile("cp.async.ca.shared.global [%0], [%1], %2;\n" ::"r"(dst), "l"(src), "n"(kBytes));
}
SGL_DEVICE void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
SGL_DEVICE void bulk_copy(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
	asm volatile("mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(bytes) : "memory");
	asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" ::"r"(dst), "l"(src), "r"(bytes), "r"(bar)
	  : "memory");
}
SGL_DEVICE void mbar_wait(uint32_t bar, uint32_t parity) {
	while (!mbar_try_wait(bar, parity)) {}
}
template <int kN>
SGL_DEVICE void fence_regs(float (&d)[kN]) {
	for (int i = 0; i < kN; ++i) asm volatile("" : "+f"(d[i])::"memory");
}
SGL_DEVICE void fence_regs(uint32_t (&a)[4]) {
	for (int i = 0; i < 4; ++i) asm volatile("" : "+r"(a[i])::"memory");
}
SGL_DEVICE uint64_t smem_desc(uint32_t addr) {
	return static_cast<uint64_t>((addr & 0x3FFFF) >> 4) | (static_cast<uint64_t>(1) << 16) | (static_cast<uint64_t>(1024 >> 4) << 32) |
	       (static_cast<uint64_t>(1) << 62);
}
SGL_DEVICE uint32_t ld_shared_u32(uint32_t addr) {
	uint32_t v;
	asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(addr));
	return v;
}
SGL_DEVICE void stmatrix_x4_trans(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
	asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n" ::"r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
SGL_DEVICE uint4 ld_shared_v4(uint32_t addr) {
	uint4 v;
	asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr) : "memory");
	return v;
}
SGL_DEVICE uint32_t scale_pair(uint32_t four, uint32_t sel) { return __byte_perm(four, 0, sel) * 16u + 0x73807380u; }
SGL_DEVICE uint2 ld_shared_v2(uint32_t addr) {
	uint2 v;
	asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "r"(addr) : "memory");
	return v;
}
SGL_DEVICE uint32_t lane_constant(uint32_t v) { return __shfl_sync(0xFFFFFFFFu, v, threadIdx.x & 31); }
SGL_DEVICE uint32_t pack_bf16x2(float lo, float hi) {
	const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
	return *reinterpret_cast<const uint32_t*>(&v);
}
SGL_DEVICE float bf16x2_lo_float(uint32_t v) { return __uint_as_float(v << 16); }
SGL_DEVICE float bf16x2_hi_float(uint32_t v) { return __uint_as_float(v & 0xFFFF0000u); }
template <bool kSwiGLU>
__host__ __device__ constexpr int epi_stride() {
	return kSwiGLU ? 64 * 2 + 16 : 128 * 2 + 16;
}
SGL_DEVICE void handoff_publish(const Params& p, int row0) {
	__threadfence();
	atomicAdd(p.expert_ids + row0 / kBlockRows, 1 << 16);
}
SGL_DEVICE void spin_until(const int32_t* c, int need, int shift) {
	while ((ld_acquire(c) >> shift) < need) __nanosleep(64);
}
template <int kCap>
SGL_DEVICE void consumer_sync() {
	named_barrier(kCap == kMaxRows ? 1 : 1 + 2 * ((threadIdx.x - 128) >> 8), kThreads);
}
template <int kRows, bool kSwiGLU, int kCap>
SGL_DEVICE void epilogue(const Params& p, uint8_t* epi, int* routes, float (&acc)[kRows / 2], int ctid, int row0, int expert, int ftile) {
	constexpr int kJ = kRows / 8;
	constexpr int kStride = epi_stride<kSwiGLU>();
	const int cwg = ctid >> 7;
	const int warp = (ctid >> 5) & 3;
	const int lane = ctid & 31;
	const float g = (expert < p.num_experts ? p.gs[expert] : p.gs_extra[expert - p.num_experts]) * 0x1p7f;
	const uint32_t gs = pack_bf16x2(g, g);
	const int route = ctid < kRows ? p.sorted_ids[row0 + ctid] : 0;
	const int m = lane >> 3;
	const uint32_t st_addr =
	  smem_u32(epi) + (kSwiGLU ? cwg * kCap * kStride : 0) + ((m >> 1) * 8 + (lane & 7)) * kStride + ((kSwiGLU ? 0 : 64 * cwg) + 16 * warp + 8 * (m & 1)) * 2;
	consumer_sync<kCap>();
	if (kSwiGLU && kCap != kMaxRows && ctid == 0 && routes[kCap + 1] > 0) handoff_publish(p, routes[kCap]);
	if (ctid < kRows) routes[ctid] = route;
	if (ctid == 0) {
		routes[kCap] = row0;
		routes[kCap + 1] = kRows;
		routes[kCap + 2] = ftile;
	}
	for (int j = 0; j < kJ; j += 2) {
		uint32_t v[4];
		for (int e = 0; e < 4; ++e) {
			const int i = 4 * j + 2 * e;
			v[e] = bf16x2_mul(pack_bf16x2(acc[i], acc[i + 1]), gs);
		}
		stmatrix_x4_trans(st_addr + j * 8 * kStride, v[0], v[1], v[2], v[3]);
	}
	consumer_sync<kCap>();
}
template <bool kSwiGLU, int kCap>
__host__ __device__ constexpr int staged_chunks() {
	return kCap * (kSwiGLU ? 8 : 16) / kThreads;
}
template <bool kSwiGLU, int kCap, bool kD = false>
SGL_DEVICE void store_staged(const Params& p, const uint8_t* epi, const int* routes, int ctid, int q) {
	constexpr int kChunks = kSwiGLU ? 8 : 16;
	constexpr int kStride = epi_stride<kSwiGLU>();
	const int i = ctid + q * kThreads, row = i / kChunks, c = i % kChunks;
	if (row >= routes[kCap + 1]) return;
	const int row0 = routes[kCap], ftile = routes[kCap + 2];
	const int route = routes[row];
	if (route >= p.num_valid) return;
	const uint32_t epi_addr = smem_u32(epi);
	if constexpr (kSwiGLU) {
		const uint4 g = ld_shared_v4(epi_addr + row * kStride + c * 16);
		const uint4 u = ld_shared_v4(epi_addr + (kCap + row) * kStride + c * 16);
		const uint32_t gate[4] = {g.x, g.y, g.z, g.w}, up[4] = {u.x, u.y, u.z, u.w};
		uint32_t y[4];
		for (int e = 0; e < 4; ++e)
			y[e] = pack_bf16x2(silu_mul(bf16x2_lo_float(gate[e]), bf16x2_lo_float(up[e])), silu_mul(bf16x2_hi_float(gate[e]), bf16x2_hi_float(up[e])));
		*reinterpret_cast<uint4*>(p.out + static_cast<int64_t>(row0 + row) * p.ldo + 64 * ftile + c * 8) = make_uint4(y[0], y[1], y[2], y[3]);
	} else {
		__nv_bfloat16* out = p.out;
		int r = route;
		if (kD && p.out_peers != nullptr) {
			const int owner = __float2int_rz((static_cast<float>(route) + 0.5f) * p.owner_inv);
			out = reinterpret_cast<__nv_bfloat16*>(p.out_peers[owner]);
			r = route - owner * p.owner_routes;
		}
		*reinterpret_cast<uint4*>(out + static_cast<int64_t>(r) * p.ldo + 128 * ftile + c * 8) = ld_shared_v4(epi_addr + row * kStride + c * 16);
	}
}
constexpr int kWsThreads = 384;
template <bool kSwiGLU, int kWide>
constexpr bool kStoreWg = kSwiGLU && kWide < 2;
constexpr int kStoreWgRegs = 128;
constexpr int kStoreRegs = 24;
constexpr int kStoreConsumerRegs = 216;
static_assert((kStoreWgRegs - 56) * 128 + (kStoreWgRegs - kStoreRegs) * 128 >= (kStoreConsumerRegs - kStoreWgRegs) * 256, "store warpgroup register budget");
constexpr int kLaunchRegs = 168;
constexpr int kProducerRegs = 56;
constexpr int kConsumerRegs = 224;
static_assert((kLaunchRegs - kProducerRegs) * 128 >= (kConsumerRegs - kLaunchRegs) * 256, "register budget");
constexpr int kLeanThreads = 640;
constexpr int kLeanRows = 32;
constexpr int kLeanConsumerRegs = 104;
static_assert((96 - kProducerRegs) * 128 >= (kLeanConsumerRegs - 96) * 512, "register budget");
constexpr int kWsStages = 4;
constexpr int kWsEpiBytes = 2 * kMaxRows * epi_stride<true>();
static_assert(kMaxRows * epi_stride<false>() <= kWsEpiBytes, "staging must fit");
constexpr int kLeanEpiBytes = 2 * kLeanRows * epi_stride<true>();
static_assert(2 * kLeanEpiBytes <= kWsEpiBytes && 2 * kLeanRows + 8 <= kMaxRows + 4, "lean staging must fit");
constexpr int kNextWords = kMaxRows + 8;
constexpr int kNextBytes = 2 * kNextWords * 4;
constexpr int kWsSmemBytes =
  kWsStages * (kTokBytes + kWordBytes + kScaleBytes) + kWsEpiBytes + (kMaxRows + 4) * 4 + kNextBytes + (2 * kWsStages + 4) * 8 + 1024;
static_assert(kWsSmemBytes < (1 << 18), "descriptor address field");
struct WsSmem {
	uint8_t* tok;
	uint32_t* words;
	uint8_t *scales, *epi;
	int* routes;
	uint32_t full, empty, tile_ready, stg;
};
struct Tile {
	int row0, rows, expert, ftile;
};
template <int kWide>
SGL_DEVICE int2 unit_tile(const Params& p, int unit, int ftiles) {
	const int f = kWide == 2 ? ftiles / 2 : ftiles;
	return make_int2((kWide == 2 ? p.num_tiles[1] : 0) + unit / f, (kWide == 2 ? 2 : 1) * (unit % f));
}
constexpr uint32_t kNoRow = 0xFFFFFFFFu;
constexpr int kWideRows = 64;
constexpr uint32_t kWideHi = 2 * kWideRows * 128;
constexpr uint32_t kPartBytes = kWordBytes + kScaleBytes;
static_assert(kWideHi + kPartBytes <= kTokBytes, "wide slot must fit");
constexpr uint32_t kLeanBlocks = 2 * kLeanRows * 128;
constexpr uint32_t kChunkStage = kU8ChunkUnits * kU8BlockBytes;
static_assert(kLeanBlocks + kChunkStage <= kTokBytes, "lean slot must fit");
template <int kRows>
constexpr int kParts = kRows <= kWideRows ? 2 : 1;
SGL_DEVICE uint32_t next_unit(const WsSmem& sm, int buf) { return sm.full - kNextBytes + buf * kNextWords * 4; }
SGL_DEVICE void st_shared_v2(uint32_t addr, uint32_t a, uint32_t b) {
	asm volatile("st.shared.v2.u32 [%0], {%1, %2};\n" ::"r"(addr), "r"(a), "r"(b) : "memory");
}
SGL_DEVICE void st_shared_u32(uint32_t addr, uint32_t a) { asm volatile("st.shared.u32 [%0], %1;\n" ::"r"(addr), "r"(a) : "memory"); }
constexpr int kUnitSlot = kMaxRows + 5;
SGL_DEVICE bool claims_units(int units) { return units > 10 * static_cast<int>(gridDim.x); }
template <bool kSwiGLU>
SGL_DEVICE int32_t* unit_claims(const Params& p) {
	return p.num_tiles + 1 + 2 * !kSwiGLU;
}
template <int kWide, bool kSwiGLU>
SGL_DEVICE void fetch_unit(const Params& p, const WsSmem& sm, int unit, int units, int buf, int step) {
	const uint32_t next = next_unit(sm, buf);
	const int row = 2 * threadIdx.x;
	if (step == 0) {
		if (threadIdx.x == 0) {
			st_shared_u32(next + kUnitSlot * 4, unit);
			if (unit < units) cp_async_ca<4>(next + (kMaxRows + 4) * 4, p.tiles + unit_tile<kWide>(p, unit, p.n_cols / 128).x);
		}
		cp_async_commit();
		return;
	}
	asm volatile("cp.async.wait_group 0;\n" ::: "memory");
	if (step == 1) named_barrier(2, 128);
	unit = static_cast<int>(ld_shared_u32(next + kUnitSlot * 4));
	if (unit >= units) {
		if (step == 2 && threadIdx.x == 0) {
			st_shared_v2(next + kMaxRows * 4, 0, 0);
			mbar_arrive(sm.tile_ready + 8 * buf);
			int32_t* claims = unit_claims<kSwiGLU>(p);
			__threadfence();
			if (claims_units(units) && atomicAdd(claims + 1, 1) == static_cast<int>(gridDim.x) - 1) {
				claims[0] = 0;
				claims[1] = 0;
			}
		}
		return;
	}
	const int info = ld_shared_u32(next + (kMaxRows + 4) * 4);
	const int row0 = (info & 0xFFFFF) * kBlockRows;
	int rows = (info >> 20) * (kBlockRows / 2);
	if (kWide == 2 && rows == 0) rows = kLeanRows / 2;
	if (step == 1) {
		if (row < rows) cp_async_ca<8>(next + row * 4, p.sorted_ids + row0 + row);
		if (threadIdx.x == 0) cp_async_ca<4>(next + (kMaxRows + 2) * 4, p.expert_ids + (info & 0xFFFFF));
		cp_async_commit();
		return;
	}
	if (row < rows) {
		const uint2 r = ld_shared_v2(next + row * 4);
		const int route[2] = {static_cast<int>(r.x), static_cast<int>(r.y)};
		uint32_t off[2];
		for (int e = 0; e < 2; ++e) {
			const int x_row = p.topk <= 0 ? row0 + row + e : p.topk & (p.topk - 1) ? route[e] / p.topk : route[e] >> (__ffs(p.topk) - 1);
			off[e] = route[e] < p.num_valid ? static_cast<uint32_t>(x_row * p.ldx * 2) : kNoRow;
		}
		st_shared_v2(next + row * 4, off[0], off[1]);
	}
	if (threadIdx.x == 0) {
		st_shared_v2(next + kMaxRows * 4, row0, rows);
		st_shared_u32(next + (kMaxRows + 3) * 4, unit_tile<kWide>(p, unit, p.n_cols / 128).y);
		mbar_arrive(sm.tile_ready + 8 * buf);
	}
}
template <int kWide, bool kSwiGLU>
SGL_DEVICE void fetch_next_at(const Params& p, const WsSmem& sm, int u, int units, uint32_t it, int ks) {
	if ((ks != 1 && ks != 5 && ks != 9) || (kWide == 2 && u + gridDim.x >= units)) return;
	int next = u + gridDim.x;
	if (kWide != 2 && ks == 1 && threadIdx.x == 0 && claims_units(units)) next = gridDim.x + atomicAdd(unit_claims<kSwiGLU>(p), 1);
	fetch_unit<kWide, kSwiGLU>(p, sm, next, units, (it / (p.k / kStageK) + 1) & 1, ks / 4);
}
SGL_DEVICE Tile published_tile(uint32_t next) {
	const uint4 t = ld_shared_v4(next + kMaxRows * 4);
	return Tile{static_cast<int>(t.x), static_cast<int>(t.y), static_cast<int>(t.z & 0xFFFF), static_cast<int>(t.w)};
}
template <int kRowIters>
SGL_DEVICE uint32_t row_offsets(uint32_t next, int r0, uint32_t (&off)[kRowIters]) {
	uint32_t valid = 0;
	for (int i = 0; i < kRowIters; ++i) {
		const uint32_t o = ld_shared_u32(next + (r0 + 16 * i) * 4);
		off[i] = o != kNoRow ? o : 0u;
		valid |= static_cast<uint32_t>(o != kNoRow) << i;
	}
	return valid;
}
template <int kRows, int kWide, bool kSwiGLU>
SGL_DEVICE void produce_tile(const Params& p, const WsSmem& sm, const Tile& t, int u, int units, uint32_t& it) {
	constexpr int kRowIters = kRows / 16;
	const int ptid = threadIdx.x;
	const int ksteps = p.k / kStageK;
	const int c = ptid & 7, r0 = ptid >> 3;
	uint32_t off[kRowIters];
	const uint32_t valid = row_offsets<kRowIters>(next_unit(sm, it / ksteps & 1), r0, off);
	const bool extra = t.expert >= p.num_experts;
	const int64_t e = extra ? t.expert - p.num_experts : t.expert;
	const int64_t chunk_bytes = static_cast<int64_t>(p.k / 128) * kU8ChunkUnits * kU8BlockBytes;
	const uint8_t* blk = reinterpret_cast<const uint8_t*>(extra ? p.w_extra : p.w) + e * (static_cast<int64_t>(p.n_cols) * p.k / 16 * 9) +
	                     (t.ftile >> 1) * chunk_bytes + 4 * (t.ftile & 1) * kU8BlockBytes;
	const uint8_t* w0 = blk + (ptid >> 6) * kU8BlockBytes + (ptid & 63) * 16;
	const uint8_t* s0 = blk + (ptid >> 4) * kU8BlockBytes + 2048 + ((ptid >> 3) & 1) * 128 + (ptid & 7) * 16;
	const uint32_t wd = smem_u32(sm.words) + ptid * 16;
	const uint32_t sd = smem_u32(sm.scales) + (ptid & 63) * 8;
	const uint32_t tok_dst = smem_u32(sm.tok) + r0 * 128 + ((c ^ (r0 & 7)) << 4);
	const char* xb = reinterpret_cast<const char*>(p.x + c * 8);
	constexpr int kP = kParts<kRows>;
	const uint32_t hi = smem_u32(sm.tok) + kWideHi;
	for (int ks = 0; ks < ksteps / kP; ++ks, ++it) {
		const uint32_t s = it % kWsStages;
		mbar_wait(sm.empty + 8 * s, ((it / kWsStages) & 1) ^ 1);
		if (kWide == 2) {
			if (ptid == 0) bulk_copy(smem_u32(sm.tok) + s * kTokBytes + kLeanBlocks, blk + ks * kChunkStage, kChunkStage, sm.full + 8 * s);
		} else {
			for (int q = 0; q < kP; ++q) {
				const int kb = kP == 2 ? ks * kP / 2 + q / 2 : ks >> 1, kh = kP == 2 ? q & 1 : ks & 1;
				const int64_t w_off = kb * (kU8ChunkUnits * kU8BlockBytes) + kh * 1024;
				const uint32_t w = q ? hi + s * kTokBytes + (q - 1) * kPartBytes + ptid * 16 : wd + s * kWordBytes;
				cp_async_16(w, w0 + w_off, true);
				cp_async_16(w + 2048, w0 + w_off + 2 * kU8BlockBytes, true);
			}
			if (ptid < 64)
				for (int q = 0; q < kP; ++q) {
					const int kb = kP == 2 ? ks * kP / 2 + q / 2 : ks >> 1, kh = kP == 2 ? q & 1 : ks & 1;
					cp_async_ca<8>(q ? hi + s * kTokBytes + (q - 1) * kPartBytes + kWordBytes + (ptid & 63) * 8 : sd + s * kScaleBytes,
					  s0 + kb * (kU8ChunkUnits * kU8BlockBytes) + kh * 8);
				}
		}
		const uint32_t dst = tok_dst + s * kTokBytes;
		for (int i = 0; i < kRowIters; ++i)
			for (int q = 0; q < kP; ++q) cp_async_16(dst + q * kRows * 128 + i * 16 * 128, xb + q * kStageK * 2 + off[i], (valid >> i) & 1u);
		cp_async_mbar_arrive(sm.full + 8 * s);
		xb += kP * kStageK * 2;
		fetch_next_at<kWide, kSwiGLU>(p, sm, u, units, it, ks);
	}
	it += ksteps - ksteps / kP;
}
template <int kRows, bool kHalves>
SGL_DEVICE void wgmma_tile(float (&acc)[kRows / 2], const uint32_t (&a)[4], uint64_t desc) {
	if constexpr (kHalves && kRows == 256) {
		wgmma_rs<128>(*reinterpret_cast<float (*)[64]>(&acc[0]), a, desc);
		wgmma_rs<128>(*reinterpret_cast<float (*)[64]>(&acc[64]), a, desc + (128 * 128 >> 4));
	} else {
		wgmma_rs<kRows>(acc, a, desc);
	}
}
template <int kRows, bool kSwiGLU, int kWide, bool kD>
SGL_DEVICE void consume_tile(const Params& p, const WsSmem& sm, const Tile& t, uint32_t& it, bool last) {
	constexpr int kAcc = kRows / 2;
	constexpr int kCap = kWide == 2 ? kLeanRows : kMaxRows;
	const int ctid = kWide == 2 ? (threadIdx.x - 128) & (kThreads - 1) : threadIdx.x - 128;
	const int pair = kWide == 2 ? (threadIdx.x - 128) / kThreads : 0;
	uint8_t* const epi = sm.epi + pair * kLeanEpiBytes;
	int* const routes = sm.routes + pair * (kLeanRows + 4);
	const int cwg = ctid >> 7;
	const int warp = (ctid >> 5) & 3;
	const int lane = ctid & 31;
	const int ksteps = p.k / kStageK;
	const int idx = kSwiGLU ? 2 * warp + cwg : 4 * cwg + warp;
	const uint32_t words0 = lane_constant(smem_u32(sm.words) + idx * 512 + lane * 16);
	const uint32_t scales0 = lane_constant(smem_u32(sm.scales) + idx * 64 + (lane >> 2) * 8);
	const uint32_t tok_hi0 = smem_u32(sm.tok) + kWideHi + idx * 512 + lane * 16;
	const uint32_t wide_scales = kWordBytes - (idx * 512 + lane * 16) + idx * 64 + (lane >> 2) * 8;
	const uint32_t lean = smem_u32(sm.tok) + kLeanBlocks + (4 * pair + (idx >> 1)) * kU8BlockBytes;
	const uint32_t lean_w = kWide == 2 ? lane_constant(lean + (idx & 1) * 512 + lane * 16) : 0;
	const uint32_t lean_s = kWide == 2 ? lane_constant(lean + 2048 + (idx & 1) * 128 + (lane >> 2) * 16) : 0;
	const uint64_t desc0 = smem_desc(smem_u32(sm.tok));
	float acc[kAcc];
	for (int i = 0; i < kAcc; ++i) acc[i] = 0.0f;
	constexpr int kQ = kRows == 192 ? 2 : 1;
	uint32_t a[2 * kQ][4];
	constexpr int kStaged = staged_chunks<kSwiGLU, kCap>();
	constexpr bool kSw = kStoreWg<kSwiGLU, kWide>;
	[[maybe_unused]] const uint32_t unit_j = it / ksteps;
	auto store = [&](int q) {
		if constexpr (!kSw) store_staged<kSwiGLU, kCap, kD>(p, epi, routes, ctid, q);
	};
	auto stage = [&](const uint32_t s, const uint32_t parity, const bool release, const int q) {
		mbar_wait(sm.full + 8 * s, parity);
		cutlass::arch::fence_view_async_shared();
		const uint32_t words = words0 + s * kWordBytes;
		const uint32_t scales = scales0 + s * kScaleBytes;
		const uint64_t desc = desc0 + s * (kTokBytes >> 4);
		const uint4 w4 = ld_shared_v4(words);
		const uint2 s2 = ld_shared_v2(scales);
		const uint32_t word[4] = {w4.x, w4.y, w4.z, w4.w};
		const uint32_t sc[4] = {s2.x, s2.x, s2.y, s2.y};
#pragma unroll
		for (int kk = 0; kk < 4; ++kk) {
			uint32_t (&ak)[4] = a[kk % (2 * kQ)];
			dequant_fragment(word[kk], scale_pair(sc[kk], kk & 1 ? 0x4341u : 0x4240u), ak);
			fence_regs(ak);
			fence_regs(acc);
			cute::warpgroup_arrive();
			wgmma_tile<kRows, kSw>(acc, ak, desc + kk * 2);
			cute::warpgroup_commit_batch();
			if (kk == 1 && q < kStaged) store(q);
			cute::warpgroup_wait<kQ>();
			fence_regs(acc);
			if (kk == kQ - 1 && release) mbar_arrive(sm.empty + 8 * ((s + kWsStages - 1) % kWsStages));
		}
	};
	uint32_t ag[2][4][4];
	auto wide_stage = [&](const uint32_t s, const uint32_t parity, const bool release, const int q) {
		constexpr int kP = kParts<kRows>;
		mbar_wait(sm.full + 8 * s, parity);
		cutlass::arch::fence_view_async_shared();
		const uint32_t hi = tok_hi0 + s * kTokBytes;
		const uint64_t desc = desc0 + s * (kTokBytes >> 4);
		uint32_t word[4 * kP], sc[4 * kP];
		for (int h = 0; h < kP; ++h) {
			const uint4 w4 = ld_shared_v4(kWide == 2 ? lean_w + s * kTokBytes + h * 1024 : h ? hi + (h - 1) * kPartBytes : words0 + s * kWordBytes);
			word[4 * h] = w4.x, word[4 * h + 1] = w4.y, word[4 * h + 2] = w4.z, word[4 * h + 3] = w4.w;
		}
		for (int h = 0; h < kP; ++h) {
			const uint2 s2 = ld_shared_v2(kWide == 2 ? lean_s + s * kTokBytes + h * 8 : h ? hi + (h - 1) * kPartBytes + wide_scales : scales0 + s * kScaleBytes);
			sc[4 * h] = sc[4 * h + 1] = s2.x;
			sc[4 * h + 2] = sc[4 * h + 3] = s2.y;
		}
#pragma unroll
		for (int h = 0; h < kP; ++h) {
			for (int kk = 0; kk < 4; ++kk) {
				dequant_fragment(word[4 * h + kk], scale_pair(sc[4 * h + kk], kk & 1 ? 0x4341u : 0x4240u), ag[h & 1][kk]);
				fence_regs(ag[h & 1][kk]);
			}
			fence_regs(acc);
			cute::warpgroup_arrive();
			for (int kk = 0; kk < 4; ++kk) wgmma_rs<kRows>(acc, ag[h & 1][kk], desc + h * (kRows * 128 >> 4) + kk * 2);
			cute::warpgroup_commit_batch();
			if (h == 0 && q < kStaged) store(q);
			cute::warpgroup_wait<1>();
			fence_regs(acc);
			if (h == 0 && release) mbar_arrive(sm.empty + 8 * ((s + kWsStages - 1) % kWsStages));
		}
	};
	for (int ks = 0; ks < ksteps / kParts<kRows>; ks += kWsStages, it += kWsStages) {
		const uint32_t parity = (it / kWsStages) & 1;
#pragma unroll
		for (int s = 0; s < kWsStages; ++s)
			if constexpr (kRows <= kWideRows)
				wide_stage(s, parity, ks + s > 0, ks + s);
			else
				stage(s, parity, ks + s > 0, ks + s);
	}
	cute::warpgroup_wait<0>();
	fence_regs(acc);
	mbar_arrive(sm.empty + 8 * ((it - 1) % kWsStages));
	it += ksteps - ksteps / kParts<kRows>;
	if constexpr (kWide != 2) {
		const uint32_t nj = unit_j + 1;
		mbar_wait(sm.tile_ready + 8 * (nj & 1), (nj >> 1) & 1);
		last = published_tile(next_unit(sm, nj & 1)).rows == 0;
	}
	if constexpr (kSw) mbar_wait(sm.stg + 8, unit_j & 1);
	epilogue<kRows, kSwiGLU, kCap>(p, epi, routes, acc, ctid, t.row0, t.expert, t.ftile + pair);
	if constexpr (kSw)
		if (ctid == 0) {
			routes[kCap + 3] = last;
			mbar_arrive(sm.stg);
		}
	if (!kSw && last) {
		for (int q = 0; q < kStaged; ++q) store(q);
		if (kSwiGLU && !kSw) {
			consumer_sync<kCap>();
			if (ctid == 0) handoff_publish(p, t.row0);
		}
	}
}
template <bool kSwiGLU, int kWide, bool kD>
__device__ __forceinline__ void consumer_loop(const Params& p, const WsSmem& sm) {
	const int ksteps = p.k / kStageK;
	uint32_t it = 0;
	mbar_wait(sm.tile_ready, 0);
	Tile t = published_tile(next_unit(sm, 0));
	while (t.rows != 0) {
		switch (t.rows) {
			case 256:
				consume_tile<256, kSwiGLU, kWide, kD>(p, sm, t, it, false);
				break;
			case 192:
				consume_tile<192, kSwiGLU, kWide, kD>(p, sm, t, it, false);
				break;
			case 128:
				consume_tile<128, kSwiGLU, kWide, kD>(p, sm, t, it, false);
				break;
			default:
				consume_tile<64, kSwiGLU, kWide, kD>(p, sm, t, it, false);
		}
		const int j = it / ksteps;
		mbar_wait(sm.tile_ready + 8 * (j & 1), (j >> 1) & 1);
		t = published_tile(next_unit(sm, j & 1));
	}
}
template <bool kProducer, bool kSwiGLU, int kWide, bool kD = false>
__device__ void unit_loop(const Params& p, const WsSmem& sm) {
	const int ftiles = p.n_cols / 128;
	const int units = kWide == 2 ? (p.num_tiles[0] - p.num_tiles[1]) * (ftiles / 2) : p.num_tiles[0] * ftiles;
	const int ksteps = p.k / kStageK;
	uint32_t it = 0;
	if constexpr (kProducer) {
		if (kWide != 2 || blockIdx.x < units)
			for (int step = 0; step < 3; ++step) fetch_unit<kWide, kSwiGLU>(p, sm, blockIdx.x, units, 0, step);
		if (kStoreWg<kSwiGLU, kWide> && blockIdx.x >= units && threadIdx.x == 0) {
			sm.routes[kMaxRows + 3] = 1;
			mbar_arrive(sm.stg);
		}
	}
	for (int u = blockIdx.x; kWide != 2 || u < units;) {
		const int j = it / ksteps;
		const uint32_t cur = next_unit(sm, j & 1);
		Tile t;
		if constexpr (kProducer) {
			if (kWide != 2 && u >= units) break;
			named_barrier(2, 128);
			t = published_tile(cur);
			if (!kSwiGLU) {
				if (threadIdx.x == 0) spin_until(p.expert_ids + t.row0 / kBlockRows, p.k / kStageK, 16);
				named_barrier(2, 128);
			} else if constexpr (kD) {
				if (threadIdx.x == 0) spin_until(p.ready, (t.row0 + t.rows + kBlockRows - 1) / kBlockRows, 0);
				named_barrier(2, 128);
			}
		} else {
			mbar_wait(sm.tile_ready + 8 * (j & 1), (j >> 1) & 1);
			t = published_tile(cur);
		}
		switch (kWide == 2 ? kLeanRows : t.rows) {
#define TILE_CASE(R) \
	if constexpr (!kProducer) \
		consume_tile<R, kSwiGLU, kWide, kD>(p, sm, t, it, u + gridDim.x >= units); \
	else \
		produce_tile<R, kWide, kSwiGLU>(p, sm, t, u, units, it); \
	break
			case 256:
				TILE_CASE(256);
			case 192:
				TILE_CASE(192);
			case 128:
				TILE_CASE(128);
			default:
				if constexpr (kWide == 2) {
					if (t.rows == kLeanRows / 2) { TILE_CASE(kLeanRows / 2); }
					TILE_CASE(kLeanRows);
				} else {
					TILE_CASE(64);
				}
		}
		if constexpr (kProducer)
			u = kWide == 2 ? u + gridDim.x : static_cast<int>(ld_shared_u32(next_unit(sm, (j + 1) & 1) + kUnitSlot * 4));
		else
			u += gridDim.x;
	}
	if constexpr (kProducer) asm volatile("cp.async.wait_all;\n" ::: "memory");
}
template <int kWide>
__device__ void store_loop(const Params& p, const WsSmem& sm) {
	const int s = threadIdx.x - 128 - kThreads;
	constexpr int kStaged = staged_chunks<true, kMaxRows>();
	if (s == 0) mbar_arrive(sm.stg + 8);
	for (int j = 0;; ++j) {
		mbar_wait(sm.stg, j & 1);
		const bool fin = sm.routes[kMaxRows + 3] != 0;
		if (sm.routes[kMaxRows + 1] > 0) {
			for (int q = 0; q < 2 * kStaged; ++q) store_staged<true, kMaxRows>(p, sm.epi, sm.routes, s + (q & 1) * 128, q >> 1);
			named_barrier(3, 128);
			if (s == 0) handoff_publish(p, sm.routes[kMaxRows]);
		}
		if (fin) break;
		if (s == 0) mbar_arrive(sm.stg + 8);
	}
}
template <bool kSwiGLU, int kWide, bool kD = false>
__global__ void __launch_bounds__(kWide == 2                 ? kLeanThreads
                                  : kStoreWg<kSwiGLU, kWide> ? kWsThreads + 128
                                                             : kWsThreads,
  1) moe_gemm_kernel(const Params __grid_constant__ p) {
	extern __shared__ uint8_t smem_raw[];
	uint8_t* base = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
	WsSmem sm;
	sm.tok = base;
	sm.words = reinterpret_cast<uint32_t*>(base + kWsStages * kTokBytes);
	sm.scales = base + kWsStages * (kTokBytes + kWordBytes);
	sm.epi = sm.scales + kWsStages * kScaleBytes;
	sm.routes = reinterpret_cast<int*>(sm.epi + kWsEpiBytes);
	sm.full = smem_u32(sm.routes + kMaxRows + 4) + kNextBytes;
	sm.empty = sm.full + 8 * kWsStages;
	sm.tile_ready = sm.empty + 8 * kWsStages;
	sm.stg = sm.tile_ready + 16;
	if (threadIdx.x == 0) {
		for (int s = 0; s < kWsStages; ++s) {
			mbar_init(sm.full + 8 * s, 128);
			mbar_init(sm.empty + 8 * s, kWide == 2 ? 2 * kThreads : kThreads);
		}
		mbar_init(sm.tile_ready, 1);
		mbar_init(sm.tile_ready + 8, 1);
		mbar_init(sm.stg, 1);
		mbar_init(sm.stg + 8, 1);
		sm.routes[kWide == 2 ? kLeanRows + 1 : kMaxRows + 1] = 0;
		if (kWide != 2) sm.routes[kMaxRows + 3] = 0;
		if (kWide == 2) sm.routes[2 * kLeanRows + 5] = 0;
	}
	__syncthreads();
	device::PDLTriggerSecondary<kWide == 1>();
	if (kWide == 2 && kSwiGLU) device::PDLTriggerSecondary<true>();
	if (threadIdx.x < 128) {
		cutlass::arch::warpgroup_reg_dealloc<kProducerRegs>();
		unit_loop<true, kSwiGLU, kWide, kD>(p, sm);
	} else if (kStoreWg<kSwiGLU, kWide> && threadIdx.x >= 128 + kThreads) {
		if constexpr (kStoreWg<kSwiGLU, kWide>) {
			cutlass::arch::warpgroup_reg_dealloc<kStoreRegs>();
			store_loop<kWide>(p, sm);
		}
	} else {
		cutlass::arch::warpgroup_reg_alloc<kWide == 2 ? kLeanConsumerRegs : kStoreWg<kSwiGLU, kWide> ? kStoreConsumerRegs : kConsumerRegs>();
		if constexpr (kWide == 2)
			unit_loop<false, kSwiGLU, kWide, kD>(p, sm);
		else
			consumer_loop<kSwiGLU, kWide, kD>(p, sm);
	}
	if (!kSwiGLU) device::PDLWaitPrimary<true>();
}
constexpr int kAlignThreads = 512;
constexpr int kAlignWarps = kAlignThreads / 32;
SGL_DEVICE int route_expert(const int32_t* topk_ids, int i, int numel, int num_experts) {
	const int e = i < numel ? topk_ids[i] : -1;
	return e >= 0 && e < num_experts ? e : -1;
}
template <bool kPlace = false>
SGL_DEVICE void count_warp_routes(const int32_t* topk_ids, int numel, int num_experts, int per_warp, int* counts, int32_t* sorted_ids = nullptr) {
	if constexpr (!kPlace) {
		for (int i = threadIdx.x; i < num_experts * kAlignWarps; i += kAlignThreads) counts[i] = 0;
		__syncthreads();
	}
	const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
	const int first = (blockIdx.x * kAlignWarps + warp) * per_warp;
	for (int i = first; i < first + per_warp; i += 32) {
		const int e = route_expert(topk_ids, i + lane, numel, num_experts);
		const uint32_t same = __match_any_sync(0xFFFFFFFFu, e);
		if constexpr (kPlace) {
			if (e >= 0) sorted_ids[counts[e * kAlignWarps + warp] + __popc(same & ((1u << lane) - 1))] = i + lane;
			__syncwarp();
		}
		if (e >= 0 && lane == __ffs(same) - 1) counts[e * kAlignWarps + warp] += __popc(same);
		__syncwarp();
	}
}
__global__ void __launch_bounds__(kAlignThreads)
  count_routes_kernel(const int32_t* __restrict__ topk_ids, int numel, int num_experts, int per_warp, int32_t* __restrict__ cta_counts) {
	extern __shared__ int counts[];
	device::PDLWaitPrimary<true>();
	count_warp_routes(topk_ids, numel, num_experts, per_warp, counts);
	__syncthreads();
	for (int e = threadIdx.x; e < num_experts; e += kAlignThreads) {
		int n = 0;
		for (int w = 0; w < kAlignWarps; ++w) n += counts[e * kAlignWarps + w];
		cta_counts[e * gridDim.x + blockIdx.x] = n;
	}
}
SGL_DEVICE bool split_last(int n, int nb) { return nb > 1 && nb % 4 == 1 && n <= (nb - 1) * kBlockRows + kBlockRows / 2; }
__global__ void __launch_bounds__(kAlignThreads)
  sort_routes_kernel(const int32_t* __restrict__ topk_ids, int numel, int num_experts, int per_warp, const int32_t* __restrict__ cta_counts,
    int32_t* __restrict__ sorted_ids, int32_t* __restrict__ expert_ids, int32_t* __restrict__ tiles, int32_t* __restrict__ num_tiles) {
	extern __shared__ int counts[];
	int* routes = counts + num_experts * kAlignWarps;
	int* start = routes + num_experts;
	int* block0 = start + num_experts;
	int* tile0 = block0 + num_experts + 1;
	int* tile_lean = tile0 + num_experts;
	const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
	device::PDLWaitPrimary<true>();
	count_warp_routes(topk_ids, numel, num_experts, per_warp, counts);
	for (int e = warp; e < num_experts; e += kAlignWarps) {
		int total = 0, before = 0;
		for (int c = lane; c < static_cast<int>(gridDim.x); c += 32) {
			const int n = cta_counts[e * gridDim.x + c];
			total += n;
			before += c < static_cast<int>(blockIdx.x) ? n : 0;
		}
		total = __reduce_add_sync(0xFFFFFFFFu, total);
		before = __reduce_add_sync(0xFFFFFFFFu, before);
		if (lane == 0) {
			routes[e] = total;
			start[e] = before;
		}
	}
	__syncthreads();
	if (warp == 0) {
		int blocks_before = 0, tiles_before = 0;
		for (int e0 = 0; e0 < num_experts; e0 += 32) {
			const int e = e0 + lane;
			const int nb = e < num_experts ? (routes[e] + kBlockRows - 1) / kBlockRows : 0, nt = (nb + 3) / 4;
			int sb = nb, st = nt;
			for (int d = 1; d < 32; d <<= 1) {
				const int ub = __shfl_up_sync(0xFFFFFFFFu, sb, d), ut = __shfl_up_sync(0xFFFFFFFFu, st, d);
				sb += lane >= d ? ub : 0;
				st += lane >= d ? ut : 0;
			}
			if (e < num_experts) {
				start[e] += (blocks_before + sb - nb) * kBlockRows;
				block0[e] = blocks_before + sb - nb;
				tile0[e] = tiles_before + st - nt;
			}
			blocks_before += __shfl_sync(0xFFFFFFFFu, sb, 31);
			tiles_before += __shfl_sync(0xFFFFFFFFu, st, 31);
		}
		int before = 0;
		for (int c = 0; c < 5; ++c) {
			for (int e0 = 0; e0 < num_experts; e0 += 32) {
				const int e = e0 + lane;
				const int n = e < num_experts ? routes[e] : 0, nb = (n + kBlockRows - 1) / kBlockRows;
				const int k = n == 0 ? -1 : n <= kBlockRows / 2 ? 4 : nb >= 4 ? 0 : 4 - nb;
				const bool lean = split_last(n, nb);
				const int nt = k == c ? (nb + 3) / 4 - lean : c == 4 && lean;
				int st = nt;
				for (int d = 1; d < 32; d <<= 1) {
					const int ut = __shfl_up_sync(0xFFFFFFFFu, st, d);
					st += lane >= d ? ut : 0;
				}
				if (k == c) tile0[e] = before + st - nt;
				if (c == 4 && lean) tile_lean[e] = before + st - nt;
				before += __shfl_sync(0xFFFFFFFFu, st, 31);
			}
			if (c == 3 && lane == 0 && blockIdx.x == 0) num_tiles[1] = before;
		}
		if (lane == 0) {
			block0[num_experts] = blocks_before;
			if (blockIdx.x == 0) {
				num_tiles[0] = tiles_before;
				for (int c = 2; c < 6; ++c) num_tiles[c] = 0;
			}
		}
	}
	__syncthreads();
	for (int e = threadIdx.x; e < num_experts; e += kAlignThreads) {
		int row = start[e];
		for (int w = 0; w < kAlignWarps; ++w) {
			const int n = counts[e * kAlignWarps + w];
			counts[e * kAlignWarps + w] = row;
			row += n;
		}
	}
	__syncthreads();
	count_warp_routes<true>(topk_ids, numel, num_experts, per_warp, counts, sorted_ids);
	for (int e = blockIdx.x; e < num_experts; e += gridDim.x) {
		const int b0 = block0[e], nb = block0[e + 1] - b0, nt = (nb + 3) / 4;
		for (int r = b0 * kBlockRows + routes[e] + threadIdx.x; r < (b0 + nb) * kBlockRows; r += kAlignThreads) sorted_ids[r] = numel;
		for (int b = threadIdx.x; b < nb; b += kAlignThreads) expert_ids[b0 + b] = e;
		const bool lean = split_last(routes[e], nb);
		const int mt = nt - lean, base = mt ? (nb - lean) / mt : 0, longer = mt ? (nb - lean) % mt : 0;
		for (int t = threadIdx.x; t < mt; t += kAlignThreads)
			tiles[tile0[e] + t] = (b0 + t * base + min(t, longer)) | ((routes[e] <= kBlockRows / 2 ? (routes[e] > kBlockRows / 4) : 2 * (base + (t < longer))) << 20);
		if (lean && threadIdx.x == 0) tiles[tile_lean[e]] = (b0 + nb - 1) | ((routes[e] - (nb - 1) * kBlockRows > kBlockRows / 4) << 20);
	}
}
template <typename T>
T* data(const tvm::ffi::TensorView& t) {
	return static_cast<T*>(t.data_ptr());
}
using namespace host;
struct Api {
	using TensorView = tvm::ffi::TensorView;
	static void prepare_kernels() {
		for (auto kernel : {moe_gemm_kernel<true, 1>, moe_gemm_kernel<false, 1>, moe_gemm_kernel<true, 2>, moe_gemm_kernel<false, 2>,
		       moe_gemm_kernel<false, 1, true>, moe_gemm_kernel<false, 2, true>, moe_gemm_kernel<true, 1, true>, moe_gemm_kernel<true, 2, true>}) {
			RuntimeDeviceCheck(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kWsSmemBytes));
		}
	}
	static void sort_routes(
	  TensorView topk_ids, TensorView sorted_ids, TensorView expert_ids, TensorView tiles, TensorView num_tiles, TensorView cta_counts, int64_t num_experts) {
		const int64_t routes = topk_ids.size(0), experts = num_experts, ctas = cta_counts.size(0) / experts;
		const int64_t warps = ctas * kAlignWarps, per_warp = ((routes + warps - 1) / warps + 31) / 32 * 32;
		const auto ids = data<const int32_t>(topk_ids);
		const int n = static_cast<int>(routes), e = static_cast<int>(experts), per = static_cast<int>(per_warp);
		const auto smem = static_cast<std::size_t>(experts * kAlignWarps * sizeof(int32_t));
		LaunchKernel(dim3(ctas), dim3(kAlignThreads), topk_ids.device(), smem).enable_pdl()(count_routes_kernel, ids, n, e, per, data<int32_t>(cta_counts));
		LaunchKernel(dim3(ctas), dim3(kAlignThreads), topk_ids.device(), smem + (5 * experts + 1) * sizeof(int32_t))
		  .enable_pdl()(sort_routes_kernel, ids, n, e, per, data<const int32_t>(cta_counts), data<int32_t>(sorted_ids), data<int32_t>(expert_ids),
		    data<int32_t>(tiles), data<int32_t>(num_tiles));
	}
	static void gemm(TensorView x, TensorView w, TensorView gs, TensorView w_extra, TensorView gs_extra, TensorView sorted_ids, TensorView expert_ids,
	  TensorView tiles, TensorView num_tiles, TensorView out, int64_t num_valid, int64_t topk, bool swiglu, TensorView extra, int64_t owner_routes,
	  int64_t num_ctas) {
		const bool ext = extra.numel() > 0;
		Params p{data<const __nv_bfloat16>(x), data<const int32_t>(w), data<const float>(gs), data<const int32_t>(sorted_ids), data<int32_t>(expert_ids),
		  data<const int32_t>(tiles), data<int32_t>(num_tiles), data<__nv_bfloat16>(out), x.stride(0), out.stride(0), static_cast<int>(x.size(1)),
		  static_cast<int>(swiglu ? 2 * out.size(1) : out.size(1)), static_cast<int>(num_valid), static_cast<int>(topk), data<const int32_t>(w_extra),
		  data<const float>(gs_extra), static_cast<int>(gs.size(0))};
		if (ext && swiglu) p.ready = data<const int32_t>(extra);
		if (ext && !swiglu) p.out_peers = data<const int64_t>(extra), p.owner_routes = static_cast<int>(owner_routes), p.owner_inv = 1.0f / owner_routes;
		const auto launch = [&](auto big, auto lean) {
			Params b = p;
			++b.num_tiles;
			LaunchKernel(dim3(num_ctas), dim3(swiglu ? kWsThreads + 128 : kWsThreads), x.device(), kWsSmemBytes).enable_pdl(!swiglu)(big, b);
			LaunchKernel(dim3(num_ctas), dim3(kLeanThreads), x.device(), kWsSmemBytes).enable_pdl()(lean, p);
		};
		if (swiglu)
			ext ? launch(moe_gemm_kernel<true, 1, true>, moe_gemm_kernel<true, 2, true>) : launch(moe_gemm_kernel<true, 1>, moe_gemm_kernel<true, 2>);
		else
			ext ? launch(moe_gemm_kernel<false, 1, true>, moe_gemm_kernel<false, 2, true>) : launch(moe_gemm_kernel<false, 1>, moe_gemm_kernel<false, 2>);
	}
};
}  // namespace sglang::nvfp4_moe_sm90
