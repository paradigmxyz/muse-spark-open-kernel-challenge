#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/warp.cuh>

#include "nvfp4_tile_decode.cuh"

namespace sglang {

namespace device::nvfp4_small_moe {

using namespace nvfp4_tile;

inline constexpr int kLocalExperts = 32;
inline constexpr int kTopK = 8;
inline constexpr int kK = 4096;
inline constexpr int kChunks = kK / 64;
inline constexpr int kQuarterChunks = kChunks / 4;
inline constexpr int kTileBytes = kChunks * 512;
inline constexpr int kW13Tiles = 2 * kK / 16;
inline constexpr int kW2Tiles = kK / 16;

inline constexpr int kWarps = 16;
inline constexpr int kThreads = 32 * kWarps;
inline constexpr int kDepth = 4;
inline constexpr int kSegs = 2;
inline constexpr int kSegBytes = 2 * kDepth * 512 + kDepth * 128;
inline constexpr int kQuarterSegs = kQuarterChunks / kDepth;
inline constexpr int kGroups = kWarps / 4;
inline constexpr int kMaxGroups = 2;
inline constexpr int kMaxVeRoutes = 8 * kMaxGroups;
inline constexpr int kMaxRoutes = 1024;
inline constexpr int kMaxVe = kLocalExperts + kMaxRoutes / 8;
static_assert(kMaxVe >= kLocalExperts + kMaxRoutes / kMaxVeRoutes, "virtual experts");
static_assert(kQuarterChunks % kDepth == 0, "a quarter is whole rounds of the load ring");
inline constexpr int kPartBytes = kGroups * 4 * 2 * kMaxGroups * 32 * 16;
inline constexpr int kSmem = kPartBytes + kWarps * kSegs * kSegBytes;

struct Params {
	const uint8_t *w13, *s13;
	const float* gs13;
	const uint8_t *w2, *s2;
	const float* gs2;
	const bf16_t* x;
	const int32_t* local_ids;
	int32_t* counters;
	bf16_t *h, *out;
	int routes, experts;
};

struct Shared {
	int16_t list[kMaxRoutes], info[kMaxRoutes], batch[kMaxRoutes / 32][2 * kLocalExperts];
	int off[2 * kLocalExperts];
	int4 ve[kMaxVe];
	int nve;
	int done[kMaxVe], ready[kMaxVe], own[kMaxVe], arrived[kGroups], freed[kGroups];
	alignas(8) uint64_t bar[kWarps][kSegs];
};

SGL_DEVICE void red_release_gpu(int32_t* p, int v) {
	asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p), "r"(v) : "memory");
}

SGL_DEVICE int atom_add_acq_rel_cta_shared(int* p, int v) {
	int old;
	asm volatile("atom.acq_rel.cta.shared::cta.add.s32 %0, [%1], %2;\n"
							 : "=r"(old)
							 : "r"(smem_u32(p)), "r"(v)
							 : "memory");
	return old;
}

SGL_DEVICE void st_release_cta_shared(int* p, int v) {
	asm volatile("st.release.cta.shared::cta.b32 [%0], %1;\n" ::"r"(smem_u32(p)), "r"(v) : "memory");
}

SGL_DEVICE int load_acquire_cta_shared(const int* p) {
	int v;
	asm volatile("ld.acquire.cta.shared::cta.b32 %0, [%1];\n" : "=r"(v) : "r"(smem_u32(p)) : "memory");
	return v;
}

SGL_DEVICE uint32_t lanemask_lt() {
	uint32_t m;
	asm("mov.u32 %0, %%lanemask_lt;\n" : "=r"(m));
	return m;
}

SGL_DEVICE int tiles_before(int x, int cta, int grid) {
	return x > cta ? (x - cta + grid - 1) / grid : 0;
}

SGL_DEVICE void build_plan(const Params& p, Shared& sh) {
	const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
	const int routes = p.routes, nb = (routes + 31) >> 5;
	for (int i = tid; i < kMaxVe; i += kThreads) sh.done[i] = sh.ready[i] = 0;
	if (tid < kGroups) sh.arrived[tid] = sh.freed[tid] = 0;
	for (int b = warp; b < nb; b += kWarps) {
		const int r = 32 * b + lane;
		int e = -1;
		if (r < routes) e = __ldcg(p.local_ids + r);
		const uint32_t same = __match_any_sync(0xffffffffu, e);
		const int rank = __popc(same & lanemask_lt());
		sh.batch[b][lane] = sh.batch[b][kLocalExperts + lane] = 0;
		__syncwarp();
		if (e >= 0 && rank == 0) sh.batch[b][e] = static_cast<int16_t>(__popc(same));
		if (r < routes) sh.info[r] = static_cast<int16_t>(e >= 0 ? (e << 8) | rank : -1);
	}
	__syncthreads();
	if (warp == 0) {
		int base = 0, vbase = 0;
		for (int x = lane; x - lane < p.experts; x += 32) {
			int c = 0;
			for (int b = 0; b < nb; ++b) c += sh.batch[b][x];
			const int incl = warp::inclusive_sum(c, lane) + base;
			sh.off[x] = incl - c;
			const int nv = (c + kMaxVeRoutes - 1) / kMaxVeRoutes;
			const int vincl = warp::inclusive_sum(nv, lane) + vbase;
			int v = vincl - nv;
			for (int j = 0; j < nv; ++j, ++v)
				sh.ve[v] = make_int4(x, incl - c + kMaxVeRoutes * j, min(kMaxVeRoutes, c - kMaxVeRoutes * j), 0);
			base = __shfl_sync(0xffffffffu, incl, 31);
			vbase = __shfl_sync(0xffffffffu, vincl, 31);
		}
		if (lane == 0) sh.nve = vbase;
	}
	__syncthreads();
}

SGL_DEVICE void build_lists(const Params& p, Shared& sh) {
	const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
	const int routes = p.routes, nb = (routes + 31) >> 5;
	for (int e = warp; e < p.experts; e += kWarps) {
		const int c = lane < nb ? sh.batch[lane][e] : 0;
		const int incl = warp::inclusive_sum(c, lane);
		if (lane < nb) sh.batch[lane][e] = static_cast<int16_t>(incl - c);
	}
	__syncthreads();
	for (int r = tid; r < routes; r += kThreads) {
		const int info = sh.info[r];
		if (info >= 0) {
			const int e = info >> 8;
			sh.list[sh.off[e] + sh.batch[r >> 5][e] + (info & 0xFF)] = static_cast<int16_t>(r);
		}
	}
	for (int v = tid; v < sh.nve; v += kThreads) {
		const int cta = static_cast<int>(blockIdx.x), grid = static_cast<int>(gridDim.x);
		sh.own[v] = tiles_before((v + 1) * (kW13Tiles / 2), cta, grid) - tiles_before(v * (kW13Tiles / 2), cta, grid);
	}
	__syncthreads();
}

struct Pair {
	const uint8_t *codes, *scales;
	int ve, pi, g1;
};

template <int kPer>
SGL_DEVICE int64_t pair_index(Pair& t, const Shared& sh, int j) {
	t.ve = j / kPer;
	t.pi = j % kPer;
	return static_cast<int64_t>(sh.ve[t.ve].x) * kPer + t.pi;
}

SGL_DEVICE Pair pair_at(const Params& p, const Shared& sh, int i, int n1) {
	Pair t;
	t.g1 = i < n1;
	const int64_t pair = t.g1 ? pair_index<kW13Tiles / 2>(t, sh, i) : pair_index<kW2Tiles / 2>(t, sh, i - n1);
	t.codes = (t.g1 ? p.w13 : p.w2) + pair * (2 * kTileBytes);
	t.scales = (t.g1 ? p.s13 : p.s2) + pair * (kChunks * 128);
	return t;
}

SGL_DEVICE void bulk_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t policy) {
	asm volatile(
			"cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n" ::
					"r"(dst),
			"l"(src), "r"(bytes), "r"(bar), "l"(policy)
			: "memory");
}

template <bool kG1>
SGL_DEVICE uint4 ld_act(const uint4* p) {
	return kG1 ? __ldg(p) : __ldcg(p);
}

struct Stream {
	uint32_t ring, bars;
	uint64_t policy;
	int grp, part, c0, n, n1, step, k, used, load_i, load_left;
	const uint8_t *load_codes, *load_scales;

	SGL_DEVICE void load_pair(const Params& p, const Shared& sh, int i) {
		load_i = i;
		load_left = 0;
		if (i >= n) return;
		const Pair pr = pair_at(p, sh, i, n1);
		load_codes = pr.codes + c0 * 512;
		load_scales = pr.scales + c0 * 128;
		load_left = kQuarterSegs;
	}

	SGL_DEVICE void issue(const Params& p, const Shared& sh, int seq) {
		if (load_left == 0) {
			if (load_i >= n) return;
			load_pair(p, sh, load_i + step);
			if (load_left == 0) return;
		}
		if ((threadIdx.x & 31) == 0) {
			const int slot = seq % kSegs;
			const uint32_t dst = ring + slot * kSegBytes, bar = bars + 8 * slot;
			asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
			mbar_expect_tx(bar, kSegBytes);
			bulk_load(dst, load_codes, kDepth * 512, bar, policy);
			bulk_load(dst + kDepth * 512, load_codes + kTileBytes, kDepth * 512, bar, policy);
			bulk_load(dst + 2 * kDepth * 512, load_scales, kDepth * 128, bar, policy);
		}
		load_codes += kDepth * 512;
		load_scales += kDepth * 128;
		--load_left;
	}
};

template <int kNG, bool kG1>
SGL_DEVICE void process_pair(const Params& p, Shared& sh, float4* part_buf, const uint8_t* ring_ptr, const Pair& cur,
														 Stream& st) {
	const int lane = static_cast<int>(threadIdx.x & 31), g = lane >> 2, t = lane & 3;
	const int4 ve = sh.ve[cur.ve];
	const uint4* brow[kNG];
#pragma unroll
	for (int G = 0; G < kNG; ++G) {
		const int r = 8 * G + g < ve.z ? 8 * G + g : 0;
		const int row = kG1 ? sh.list[ve.y + r] / kTopK : ve.y + r;
		brow[G] = reinterpret_cast<const uint4*>((kG1 ? p.x : p.h) + static_cast<int64_t>(row) * kK + 16 * t) + 8 * st.c0;
	}
	constexpr int kBufs = kNG == 1 ? 2 : 1;
	uint4 b[kBufs][kNG][2];
#pragma unroll
	for (int G = 0; G < kNG; ++G)
#pragma unroll
		for (int u = 0; u < 2; ++u) b[0][G][u] = ld_act<kG1>(brow[G] + u);
	float acc[2][kNG][4] = {}, sum[2][kNG][4] = {};
	const int round = st.k;
	float4* base = part_buf + st.grp * 4 * 2 * kMaxGroups * 32 + lane;
	if (round > 0)
		while (load_acquire_cta_shared(&sh.freed[st.grp]) < round) __nanosleep(128);
#pragma unroll 1
	for (int sg = 0; sg < kQuarterSegs; ++sg) {
		const int slot = st.used % kSegs;
		mbar_wait(st.bars + 8 * slot, (st.used / kSegs) & 1);
		const uint8_t* seg = ring_ptr + slot * kSegBytes;
		const uint4* bs[kNG];
#pragma unroll
		for (int G = 0; G < kNG; ++G) bs[G] = brow[G] + 8 * (sg * kDepth);
#pragma unroll
		for (int cc = 0; cc < kDepth; ++cc) {
			if constexpr (kBufs == 2) {
				if (sg + 1 < kQuarterSegs || cc + 1 < kDepth) {
#pragma unroll
					for (int u = 0; u < 2; ++u) b[(cc + 1) & 1][0][u] = ld_act<kG1>(bs[0] + 8 * (cc + 1) + u);
				}
			}
			const uint4 w0 = *reinterpret_cast<const uint4*>(seg + cc * 512 + lane * 16);
			const uint4 w1 = *reinterpret_cast<const uint4*>(seg + (kDepth + cc) * 512 + lane * 16);
			const uint32_t sw = *reinterpret_cast<const uint32_t*>(seg + 2 * kDepth * 512 + cc * 128 + lane * 4);
			const uint32_t rows0 = scale_rows(sw, 0), rows1 = scale_rows(sw, 1);
			const uint32_t ws0[4] = {w0.x, w0.y, w0.z, w0.w};
			const uint32_t ws1[4] = {w1.x, w1.y, w1.z, w1.w};
#pragma unroll
			for (int s = 0; s < 4; ++s) {
				uint32_t a0[4], a1[4];
				dequant8_rows(ws0[s], rows0, a0);
				dequant8_rows(ws1[s], rows1, a1);
#pragma unroll
				for (int G = 0; G < kNG; ++G) {
					const uint4& bv = b[kBufs == 2 ? (cc & 1) : 0][G][s >> 1];
					mma16816(acc[0][G], a0, (s & 1) ? bv.z : bv.x, (s & 1) ? bv.w : bv.y);
					mma16816(acc[1][G], a1, (s & 1) ? bv.z : bv.x, (s & 1) ? bv.w : bv.y);
				}
				if constexpr (kBufs == 1) {
					if ((s & 1) && (sg + 1 < kQuarterSegs || cc + 1 < kDepth)) {
#pragma unroll
						for (int G = 0; G < kNG; ++G)
							b[0][G][s >> 1] = ld_act<kG1>(bs[G] + 8 * (cc + 1) + (s >> 1));
					}
				}
			}
		}
		__syncwarp();
		st.issue(p, sh, st.used + kSegs);
		++st.used;
	}
	if (st.part == 0) {
#pragma unroll
		for (int m = 0; m < 2; ++m)
#pragma unroll
			for (int G = 0; G < kNG; ++G)
#pragma unroll
				for (int i = 0; i < 4; ++i) sum[m][G][i] = __fadd_rn(sum[m][G][i], acc[m][G][i]);
	}
#pragma unroll
	for (int m = 0; m < 2; ++m)
#pragma unroll
		for (int G = 0; G < kNG; ++G) {
			if (st.part == 0)
				base[(m * kMaxGroups + G) * 32] = make_float4(sum[m][G][0], sum[m][G][1], sum[m][G][2], sum[m][G][3]);
			else
				base[((st.part * 2 + m) * kMaxGroups + G) * 32] =
						make_float4(acc[m][G][0], acc[m][G][1], acc[m][G][2], acc[m][G][3]);
		}
	__syncwarp();
	int old = 0;
	if (lane == 0) old = atom_add_acq_rel_cta_shared(&sh.arrived[st.grp], 1);
	old = __shfl_sync(0xffffffffu, old, 0);
	if (old != 4 * (round + 1) - 1) return;
	__syncwarp();
#pragma unroll
	for (int qq = 0; qq < 4; ++qq)
#pragma unroll
		for (int m = 0; m < 2; ++m)
#pragma unroll
			for (int G = 0; G < kNG; ++G) {
				const float4 v = base[((qq * 2 + m) * kMaxGroups + G) * 32];
				const float x[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
				for (int i = 0; i < 4; ++i) sum[m][G][i] = qq ? __fadd_rn(sum[m][G][i], x[i]) : x[i];
			}
	__syncwarp();
	if (lane == 0) st_release_cta_shared(&sh.freed[st.grp], round + 1);
	const float s = __fmul_rn(kG1 ? p.gs13[2 * ve.x] : p.gs2[ve.x], 256.0f);
	const float su = kG1 ? __fmul_rn(p.gs13[2 * ve.x + 1], 256.0f) : 0.0f;
#pragma unroll
	for (int m = 0; m < 2; ++m)
#pragma unroll
		for (int G = 0; G < kNG; ++G)
#pragma unroll
			for (int j = 0; j < 2; ++j) {
				const int rv = 8 * G + 2 * t + j;
				if (rv >= ve.z) continue;
				if constexpr (kG1) {
					const float gate = __fmul_rn(sum[m][G][j], s), up = __fmul_rn(sum[m][G][2 + j], su);
					const float v = __fdividef(gate, 1.0f + __expf(-gate)) * up;
					p.h[static_cast<int64_t>(ve.y + rv) * kK + 8 * (2 * cur.pi + m) + g] = __float2bfloat16(v);
				} else {
					bf16_t* dst = p.out + static_cast<int64_t>(sh.list[ve.y + rv]) * kK + 16 * (2 * cur.pi + m) + g;
					dst[0] = __float2bfloat16(__fmul_rn(sum[m][G][j], s));
					dst[8] = __float2bfloat16(__fmul_rn(sum[m][G][2 + j], s));
				}
			}
	if constexpr (kG1) {
		__syncwarp();
		if (lane == 0 && atom_add_acq_rel_cta_shared(&sh.done[cur.ve], 1) == sh.own[cur.ve] - 1)
			red_release_gpu(p.counters + cur.ve, 2 * sh.own[cur.ve]);
	}
}

template <int kNG>
SGL_DEVICE void dispatch_pair(int ng, const Params& p, Shared& sh, float4* part_buf, const uint8_t* ring_ptr,
															const Pair& cur, Stream& st) {
	if constexpr (kNG < kMaxGroups) {
		if (ng > kNG) return dispatch_pair<kNG + 1>(ng, p, sh, part_buf, ring_ptr, cur, st);
	}
	if (cur.g1)
		process_pair<kNG, true>(p, sh, part_buf, ring_ptr, cur, st);
	else
		process_pair<kNG, false>(p, sh, part_buf, ring_ptr, cur, st);
}

SGL_DEVICE void wait_h(const Params& p, Shared& sh, int v) {
	if (load_acquire_cta_shared(&sh.ready[v])) return;
	if ((threadIdx.x & 31) == 0) {
		while (load_acquire_gpu(p.counters + v) < kW13Tiles) __nanosleep(128);
		st_release_cta_shared(&sh.ready[v], 1);
	}
	__syncwarp();
	(void)load_acquire_cta_shared(&sh.ready[v]);
}

__global__ __launch_bounds__(kThreads, 1) void small_moe_kernel(const __grid_constant__ Params p) {
	extern __shared__ __align__(128) uint8_t smem_raw[];
	__shared__ Shared sh;
	float4* part_buf = reinterpret_cast<float4*>(smem_raw);
	const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
	uint8_t* ring_ptr = smem_raw + kPartBytes + warp * (kSegs * kSegBytes);
	if (lane == 0) {
		for (int j = 0; j < kSegs; ++j) mbar_init(smem_u32(&sh.bar[warp][j]), 1);
		asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
	}
	device::PDLWaitPrimary<true>();
	build_plan(p, sh);
	const int cta = static_cast<int>(blockIdx.x), grid = static_cast<int>(gridDim.x);
	Stream st;
	st.ring = smem_u32(ring_ptr);
	st.bars = smem_u32(&sh.bar[warp][0]);
	asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(st.policy));
	st.n1 = sh.nve * (kW13Tiles / 2);
	st.n = st.n1 + sh.nve * (kW2Tiles / 2);
	st.grp = warp / 4;
	st.part = warp % 4;
	st.c0 = st.part * kQuarterChunks;
	st.step = kGroups * grid;
	st.k = 0;
	st.used = 0;
	st.load_pair(p, sh, cta + grid * st.grp);
	__syncwarp();
	for (int j = 0; j < kSegs; ++j) st.issue(p, sh, j);
	build_lists(p, sh);
	device::PDLTriggerSecondary<true>();
	for (int i = cta + grid * st.grp; i < st.n; i += st.step, ++st.k) {
		const Pair cur = pair_at(p, sh, i, st.n1);
		if (!cur.g1) wait_h(p, sh, cur.ve);
		dispatch_pair<1>((sh.ve[cur.ve].z + 7) >> 3, p, sh, part_buf, ring_ptr, cur, st);
	}
}

__global__ void local_ids_kernel(const int32_t* __restrict__ topk_ids, int32_t* __restrict__ local_ids,
																 int32_t* __restrict__ counters, const int32_t* __restrict__ reps,
																 const int32_t* __restrict__ pol, int routes, int local_start, int nrep) {
	__shared__ int cnt[256], rep_of[256], pol_s[256], load[8];
	__shared__ unsigned moved;
	const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, n = 8 * nrep;
	if (tid < 256) cnt[tid] = 0, rep_of[tid] = -1;
	device::PDLWaitPrimary<true>();
	device::PDLTriggerSecondary<true>();
	const int x = tid < routes ? topk_ids[tid] : -1;
	const int r = tid < n ? reps[tid] : -1;
	if (n && tid < 256) pol_s[tid] = pol[tid];
	int k = -1, s = -1;
	if (n) {
		const auto w = [](int c) { return ((c + 15) >> 4) * 3 + (c >> 3); };
		__syncthreads();
		s = r >= 0 ? pol_s[r] : -1;
		if (s >= 0) rep_of[s] = tid;
		if (static_cast<unsigned>(x) < 256) atomicAdd(&cnt[x], 1);
		__syncthreads();
		if (tid < 256) {
			const int u = __reduce_add_sync(~0u, rep_of[tid] < 0 ? w(cnt[tid]) : 0);
			if (lane == 0) load[tid >> 5] = u;
		}
		__syncthreads();
		if (tid < 32) {
			const int u = s < 0 ? 0 : w(cnt[s]), h = s >> 5 & 7, q = lane & 7;
			uint64_t L = 0;
			for (int i = 0; i < 8; ++i) L |= uint64_t(load[i]) << 8 * i;
			int d = h;
			for (int j = 0; j < nrep; ++j) {
				if (lane >> 3 == j && (L >> 8 * q & 255) < (L >> 8 * h & 255)) d = q;
				const uint64_t a = lane >> 3 == j ? uint64_t(u) << 8 * d : 0;
				L += __reduce_add_sync(~0u, unsigned(a)) | uint64_t(__reduce_add_sync(~0u, unsigned(a >> 32))) << 32;
			}
			const auto key = [&](uint64_t v) {
				const unsigned lo = v, hi = v >> 32, x = __vmaxu4(lo, hi), y = __vmaxu4(x, x >> 16);
				return (__vmaxu4(y, y >> 8) & 255) << 24 | (__dp4a(lo, lo, 0u) + __dp4a(hi, hi, 0u)) << 5 | lane;
			};
			for (int f = 0; f < 2; ++f) {
				const uint64_t F = L + (uint64_t(u) << 8 * (d == h ? q : h)) - (uint64_t(u) << 8 * d);
				const unsigned kf = key(F), b = __reduce_min_sync(~0u, u ? kf : ~0u);
				if (b >> 5 >= key(L) >> 5) break;
				L = __shfl_sync(~0u, F, b & 31);
				if (lane == (b & 31)) d = d == h ? q : h;
			}
			const unsigned m = __ballot_sync(~0u, u && d != h);
			if (lane == 0) moved = m;
		}
		__syncthreads();
		k = static_cast<unsigned>(x) < 256 ? rep_of[x] : -1;
	}
	int e = x - local_start;
	e = e >= 0 && e < kLocalExperts ? e : -1;
	if (k >= 0 && moved >> k & 1) e = (k & 7) == local_start >> 5 ? kLocalExperts + (k >> 3) : -1;
	if (tid < routes) local_ids[tid] = e;
	if (tid < kMaxVe) counters[tid] = 0;
}

}

using namespace host;
using namespace host::nvfp4_tile;
namespace sm = device::nvfp4_small_moe;

struct MuseNvfp4SmallMoe {
	static void plan(TensorView topk_ids, TensorView local_ids, TensorView counters, TensorView reps, TensorView pol,
									 int64_t local_start) {
		const int64_t routes = topk_ids.numel(), n = reps.numel();
		RuntimeCheck(local_ids.numel() == routes && routes <= 1024 && counters.numel() == sm::kMaxVe &&
										 n % 8 == 0 && n <= 32 && (n == 0 || pol.numel() == 256), "plan shapes");
		LaunchKernel(dim3(1), dim3(1024), topk_ids.device())
				.enable_pdl()(sm::local_ids_kernel, ptr<const int32_t>(topk_ids), ptr<int32_t>(local_ids),
														 ptr<int32_t>(counters), ptr<const int32_t>(reps), ptr<const int32_t>(pol),
														 static_cast<int>(routes), static_cast<int>(local_start), static_cast<int>(n / 8));
	}

	static void experts(TensorView x, TensorView local_ids, TensorView counters, TensorView w13, TensorView s13,
											TensorView gs13, TensorView w2, TensorView s2, TensorView gs2, TensorView h, TensorView out) {
		const int64_t tokens = x.size(0), routes = local_ids.numel(), experts = gs2.numel();
		RuntimeCheck(x.is_contiguous() && x.size(1) == sm::kK && routes == tokens * sm::kTopK && routes <= sm::kMaxRoutes &&
										 h.is_contiguous() && out.is_contiguous() && h.numel() == routes * sm::kK &&
										 out.numel() == routes * sm::kK && counters.numel() == sm::kMaxVe,
								 "x [tokens, 4096], h / out [routes, 4096] contiguous, routes <= 1024");
		RuntimeCheck(experts >= sm::kLocalExperts && experts <= 2 * sm::kLocalExperts && gs13.numel() == 2 * experts &&
										 gs13.is_contiguous() && bank_ok(experts, w13, s13, w2, s2),
								 "weights: 32 to 64 experts, tile layout, contiguous");
		if (tokens == 0) return;
		const DLDevice dl_device = x.device();
		constexpr auto kernel = sm::small_moe_kernel;
		static const int sms = sm_count(dl_device.device_id, sm::kSmem, kernel);
		const sm::Params params{ptr<uint8_t>(w13), ptr<uint8_t>(s13), ptr<float>(gs13), ptr<uint8_t>(w2), ptr<uint8_t>(s2),
														ptr<float>(gs2), ptr<bf16_t>(x), ptr<int32_t>(local_ids), ptr<int32_t>(counters),
														ptr<bf16_t>(h), ptr<bf16_t>(out), static_cast<int>(routes), static_cast<int>(experts)};
		LaunchKernel(dim3(static_cast<uint32_t>(sms)), dim3(sm::kThreads), dl_device, sm::kSmem)
				.enable_pdl()(kernel, params);
	}
};

}
