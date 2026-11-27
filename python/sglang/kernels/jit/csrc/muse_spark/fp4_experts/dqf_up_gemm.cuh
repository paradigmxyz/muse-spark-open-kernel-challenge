// Pipeline: SGLang's nvfp4_w4a16_sm90.cuh grouped kernel (Copyright 2026 SGLang Team, Apache License 2.0).

#pragma once

#include "tile_common.cuh"
#include <type_traits>
#include <utility>

namespace sglang::muse_spark_prefill::dqf_up {

using namespace dqf;

constexpr int NW = 16, NC = NW * 32, NS = 4, SB = 37888;
constexpr int WQ = 8192, WSC = 1024;
constexpr int XOFF = 16384, NPAIR = 18432, NXW = 8192;
constexpr int EST = 264, SMEM = 1024 + NS * SB + 128 * EST * 2;
constexpr int TOKMAX = 128, MS_ROWS = 16, KC = 64, RB1 = 32, RB2 = 16;
constexpr int NTT_BITS = 24;
constexpr u32 ALL = 0xffffffffu;

struct Maps {
	TmaMap x128[2], x64[2], xn[2][3], wq[2], ws[2];
};

struct Watch {
	volatile int* ab;
	int* err;
	int err0;
};
template <class Ready>
SGL_DEVICE bool wait_or_abort(const Watch& w, Ready ready) {
	u64 t0 = 0;
	for (u32 it = 0;; ++it) {
		if (ready()) return true;
		if ((it & 63) == 0) {
			if (*w.ab || *(volatile int*)w.err != w.err0) {
				*w.ab = 1;
				return false;
			}
			u64 t = globaltimer_ns();
			if (t0 == 0) {
				t0 = t;
			} else if (t - t0 > 5000000000ull) {
				*w.ab = 1;
				atomicAdd(w.err, 1);
				return false;
			}
		}
	}
}
SGL_DEVICE bool bar_wait(const Watch& w, u32 bar, u32 parity) {
	return wait_or_abort(w, [&] { return mbar_test(bar, parity) != 0; });
}
SGL_DEVICE void tma_rows(u32 dst, const TmaMap* map, int c0, int c1, u32 bar) {
	asm volatile(
			"cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
			" [%0], [%1, {%2, %3}], [%4];"
			:
			: "r"(dst), "l"(map), "r"(c0), "r"(c1), "r"(bar)
			: "memory");
}

struct UnitAt {
	int q, s;
	u32 ssel;
};
SGL_DEVICE UnitAt unit_at(int mode, int c, int u, int w, int lane) {
	UnitAt o;
	int grp = mode == 1 ? 2 * u + c : 2 * c + u;
	o.q = grp * 512 + lane * 16 + w * 4;
	o.s = WQ + (lane & 3) * 256 + grp * 64 + (lane >> 2) * 8 + (w >> 1) * 4;
	o.ssel = 0x4040u | ((2u + (w & 1)) << 8) | (u32)(w & 1);
	return o;
}
template <int N, int TN>
SGL_DEVICE void chunk_mma(float (&acc)[TN / 2], u32 (&r)[16], const u8* wb, const UnitAt& at, u32 xa) {
	u64 d0 = wg_desc(xa);
	u32 sp = sc2(__byte_perm(*(const u32*)(wb + at.s), 0, at.ssel));
#pragma unroll
	for (int j = 0; j < 4; j++)
		dec4(*(const u32*)(wb + j * 2048 + at.q), sp, &r[4 * j]);
	wg_fence();
#pragma unroll
	for (int j = 0; j < 4; j++)
		wg_mma<N>(acc, &r[4 * j], d0 + 2 * j);
}
template <int V>
using IC = std::integral_constant<int, V>;

SGL_DEVICE int mx_w(int nv) {
	return nv <= MS_ROWS ? (nv + 7) / 8 * 8 : nv <= 32 ? 32 : nv <= 64 ? 64 : 128;
}

struct TileInfo {
	int t, mode, e, rb, row0, nv, jt;
};
struct Plan {
	int perm[32], info[32], jt0[32], totj;
};
SGL_DEVICE void plan_warp(Plan* pl, const int* __restrict__ counts) {
	int lane = threadIdx.x & 31, c = __ldg(counts + lane);
	int pos = 0;
#pragma unroll
	for (int j = 0; j < 32; j++) {
		int a = __shfl_sync(ALL, c, j);
		pos += a > c || (a == c && j < lane);
	}
	pl->perm[pos] = lane;
	__syncwarp();
	int pc = __shfl_sync(ALL, c, pl->perm[lane]), pn = (pc + TOKMAX - 1) / TOKMAX;
	int incl = warp_prefix_sum(pn, lane, ALL);
	pl->info[lane] = pc > 0 ? pn | ((((pc + pn - 1) / pn + 31) / 32) << NTT_BITS) : 0;
	pl->jt0[lane] = incl - pn;
	if (lane == 31) pl->totj = incl;
	__syncwarp();
}
SGL_DEVICE TileInfo locate_warp(const Plan* pl, const int* __restrict__ counts, const int* __restrict__ starts, int t) {
	int lane = threadIdx.x & 31, total1 = pl->totj * RB1;
	TileInfo o;
	o.t = t;
	o.mode = t < total1 ? 1 : 2;
	int tq = o.mode == 1 ? t : t - total1, rbm = o.mode == 1 ? RB1 : RB2;
	int pos = __popc(__ballot_sync(ALL, pl->jt0[lane] * rbm <= tq)) - 1;
	int lt = tq - pl->jt0[pos] * rbm;
	o.e = pl->perm[pos];
	int inf = pl->info[pos], ntt = inf & ((1 << NTT_BITS) - 1), tsz = (inf >> NTT_BITS) * 32;
	o.rb = lt / ntt;
	int tt = lt - o.rb * ntt;
	o.row0 = __ldg(starts + o.e) + tt * tsz;
	o.nv = min(tsz, __ldg(counts + o.e) - tt * tsz);
	o.jt = pl->jt0[pos] + tt;
	return o;
}
SGL_DEVICE int4 tl_pack(const TileInfo& o) {
	return make_int4(o.e, o.rb | o.mode << 16 | (o.t >= 0 ? mx_w(o.nv) : 0) << 20, o.row0, o.nv);
}

__global__ void __launch_bounds__((NW + 4) * 32, 1)
		dqf_up_kernel(const __grid_constant__ Maps mp, const int* __restrict__ counts, const int* __restrict__ starts,
				const bf16_t* __restrict__ gs13, const bf16_t* __restrict__ gs2, bf16_t* act, bf16_t* down,
				int* __restrict__ ctr, int* __restrict__ err, const __grid_constant__ Mbox mb) {
#if SMALL_M_SM90
	int *counter = ctr, *zeroed = ctr + 1, *cnt1 = ctr + 2;
	extern __shared__ u8 mraw[];
	__shared__ __align__(8) u64 bars[2 * NS + 2];
	__shared__ int s_tq[8];
	__shared__ int4 s_tl[8];
	__shared__ int s_tj[8];
	__shared__ __align__(8) u64 tbars[8], sbars[8], gbars[8];
	__shared__ Plan s_plan;
	__shared__ int s_ab;
	int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
	u32 raw = su32(mraw), sb = (raw + 1023) & ~1023u;
	u8* sp0 = mraw + (sb - raw);
	bf16_t* obuf = (bf16_t*)(sp0 + NS * SB);
	u32 bfull = su32(bars), bempty = bfull + 8 * NS, epf = bempty + 8 * NS, epe = epf + 8;
	if (tid == 0) {
		s_ab = 0;
		for (int s = 0; s < NS; s++) {
			mbar_init(bfull + 8 * s, 1);
			mbar_init(bempty + 8 * s, NW);
		}
		mbar_init(epf, NC);
		mbar_init(epe, 96);
		for (int s = 0; s < 8; s++) {
			mbar_init(su32(&tbars[s]), 1);
			mbar_init(su32(&sbars[s]), 1);
			mbar_init(su32(&gbars[s]), 1);
		}
		asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
	}
	if (tid >= NC && tid < NC + 14) tma_prefetch((const TmaMap*)&mp + (tid - NC));
	__syncthreads();
	u32 btq = su32(tbars), bsl = su32(sbars), bgo = su32(gbars);
	if (warp >= NW) {
		asm volatile("setmaxnreg.dec.sync.aligned.u32 32;");
		pdl_wait();
		Watch wt{&s_ab, err, *(volatile int*)err};
		if (warp == NW) {
			plan_warp(&s_plan, counts);
			int total = s_plan.totj * (RB1 + RB2);
			u32 gch = 0;
			u64 pol = evict_first_policy();
			auto free_stage = [&](u32 g) {
				return g < NS || __all_sync(ALL, bar_wait(wt, bempty + 8 * (g % NS), ((g / NS) - 1) & 1));
			};
			bool live = true;
			for (int k = 0; live; k++) {
				int t, jt;
				int4 tl;
				if (k == 0) {
					TileInfo o{-1, 0, 0, 0, 0, 0, 0};
					int v = 0;
					if (lane == 0) v = atomicAdd(counter, 1);
					v = __shfl_sync(ALL, v, 0);
					if (v == 0) {
						for (int i = lane; i < s_plan.totj; i += 32)
							cnt1[i] = 0;
						__threadfence();
						__syncwarp();
						if (lane == 0) {
							__threadfence();
							atomicExch(zeroed, 1);
							v = atomicAdd(counter, 1);
						}
						v = __shfl_sync(ALL, v, 0);
					}
					if (v - 1 < total) o = locate_warp(&s_plan, counts, starts, v - 1);
					t = o.t;
					tl = tl_pack(o);
					jt = o.jt;
					if (lane == 0) {
						s_tq[0] = t;
						s_tl[0] = tl;
						s_tj[0] = jt;
					}
				} else {
					if (!__all_sync(ALL, bar_wait(wt, bsl + 8 * (k & 7), ((k >> 3) - ((k & 7) == 0 ? 1 : 0)) & 1))) break;
					t = s_tq[k & 7];
					tl = s_tl[k & 7];
					jt = s_tj[k & 7];
				}
				__syncwarp();
				if (lane == 0) mbar_arrive(btq + 8 * (k & 7));
				if (t < 0) break;
				int e = tl.x, rb = tl.y & 0xFFFF, mode = (tl.y >> 16) & 15, W = tl.y >> 20, row0 = tl.z;
				const TmaMap* wqm = &mp.wq[mode - 1];
				const TmaMap* wsm = &mp.ws[mode - 1];
				int c1 = mode == 1 ? rb : 0, c2 = mode == 1 ? 0 : rb, wr0 = e * (KC * 4);
				if (mode == 2) {
					int ready = 0;
					if (lane == 0)
						ready = wait_or_abort(wt, [&] {
							if (ld_acquire(zeroed) && ld_acquire(&cnt1[jt]) >= RB1) return true;
							__nanosleep(128);
							return false;
						});
					if (!__shfl_sync(ALL, ready, 0)) break;
					__syncwarp();
					ld_acquire(&cnt1[jt]);
					asm volatile("fence.proxy.async.global;" ::: "memory");
				}
				auto load = [&](int s, u32 at, int wo, const TmaMap* bm, int c) {
					tma4d(at + wo, wqm, 0, c1, c2, wr0 + c * 4, bfull + 8 * s, pol);
					tma4d(at + wo + WQ, wsm, 0, c1, c2, wr0 + c * 4, bfull + 8 * s, pol);
					tma_rows(at, bm, c * 64, row0, bfull + 8 * s);
				};
				if (W <= 64) {
					const TmaMap* bm = W <= 32 ? &mp.xn[mode - 1][W == 8 ? 0 : W == 16 ? 1 : 2] : &mp.x64[mode - 1];
					int ex = 2 * (W * 128 + WQ + WSC);
					int cgo = KC - 8;
					for (int c = 0; c < KC; c += 2, gch++) {
						int s = gch % NS;
						if (!(live = free_stage(gch))) break;
						if (lpd_elect()) {
							mbar_arrive_expect(bfull + 8 * s, ex);
#pragma unroll
							for (int j = 0; j < 2; j++)
								load(s, sb + s * SB + j * NPAIR, NXW, bm, c + j);
							if (c == cgo) mbar_arrive(bgo + 8 * (k & 7));
						}
					}
				} else {
					const TmaMap* bmw = &mp.x128[mode - 1];
					int ex = 128 * 128 + WQ + WSC;
					auto wide = [&](int s, int c) {
						if (!(live = free_stage(gch))) return false;
						if (lpd_elect()) {
							mbar_arrive_expect(bfull + 8 * s, ex);
							load(s, sb + s * SB, XOFF, bmw, c);
							if (c == KC - 4) mbar_arrive(bgo + 8 * (k & 7));
						}
						gch++;
						return true;
					};
					if ((gch % NS) == 0) {
						for (int c = 0; live && c < KC; c += NS)
#pragma unroll
							for (int s = 0; s < NS && wide(s, c + s); s++) {
							}
					} else {
						for (int c = 0; c < KC && wide(gch % NS, c); c++) {
						}
					}
				}
			}
			if (lane == 0) drain_full(bfull, gch);
			__syncwarp();
		} else {
			int ct = tid - (NC + 32);
			for (int k = 0;; k++) {
				bool ok = bar_wait(wt, btq + 8 * (k & 7), (k >> 3) & 1);
				if (any_of<2, 96>(!ok || s_tq[k & 7] < 0 || *wt.ab)) break;
				if (warp == NW + 1) {
					int kk = k + 1, total = s_plan.totj * (RB1 + RB2);
					bool go = __all_sync(ALL, bar_wait(wt, bgo + 8 * (k & 7), (k >> 3) & 1));
					int t_ = total;
					if (go && lane == 0) t_ = atomicAdd(counter, 1) - 1;
					t_ = __shfl_sync(ALL, t_, 0);
					TileInfo o{-1, 0, 0, 0, 0, 0, 0};
					if (t_ < total) o = locate_warp(&s_plan, counts, starts, t_);
					if (lane == 0) {
						s_tq[kk & 7] = o.t;
						s_tl[kk & 7] = tl_pack(o);
						s_tj[kk & 7] = o.jt;
						mbar_arrive(bsl + 8 * (kk & 7));
					}
					__syncwarp();
				}
				int4 tl = s_tl[k & 7];
				int jt = s_tj[k & 7], e = tl.x, rb = tl.y & 0xFFFF, row0 = tl.z, nv = tl.w;
				ok = bar_wait(wt, epf, k & 1) && !*wt.ab;
				if (((tl.y >> 16) & 15) == 1) {
					float gsc = __bfloat162float(gs13[e]);
					for (int i = ct; ok && i < nv * 16; i += 96) {
						int tok = i >> 4, c8 = (i & 15) * 8;
						uint4 a = *(const uint4*)(obuf + tok * EST + c8);
						uint4 b = *(const uint4*)(obuf + tok * EST + 128 + c8);
						*(uint4*)(act + (size_t)(row0 + tok) * 4096 + rb * 128 + c8) = silu_mul8(a, b, gsc);
					}
					asm volatile("fence.proxy.async.global;" ::: "memory");
					__threadfence();
					if (!any_of<2, 96>(!ok || *wt.ab) && ct == 0 && wait_or_abort(wt, [&] {
								if (ld_acquire(zeroed)) return true;
								__nanosleep(32);
								return false;
							})) {
						__threadfence();
						atomicAdd(&cnt1[jt], 1);
					}
				} else {
					epilogue_tile<1>((const u8*)obuf, ct, e, 2 * rb, row0, ok ? nv : 0, 1, gs2, down, 4096, mb);
				}
				mbar_arrive(epe);
			}
			if (mb.slot_of) mbox_done(mb, ct, [] { any_of<2, 96>(false); });
		}
		return;
	}
	asm volatile("setmaxnreg.inc.sync.aligned.u32 112;");
	pdl_wait();
	Watch wt{&s_ab, err, *(volatile int*)err};
	u32 gch = 0;
	for (int k = 0;; k++) {
		bool ok = bar_wait(wt, btq + 8 * (k & 7), (k >> 3) & 1);
		int t = s_tq[k & 7];
		if (any_of<1, NC>(!ok || *wt.ab) || t < 0) break;
		int4 tl = s_tl[k & 7];
		int mode = (tl.y >> 16) & 15, ntok = tl.w;
		int half = warp / 8, unit = (warp / 4) & 1;
		UnitAt at = unit_at(mode, half, unit, warp % 4, lane);
		auto tile = [&](auto Nc) {
			constexpr int NV = decltype(Nc)::value, W = NV <= MS_ROWS ? NV : NV <= 32 ? 32 : NV <= 64 ? 64 : 128;
			constexpr int AW = (NV + 15) / 16 * 16;
			float acc[AW / 2];
			u32 ra[16], rb_[16];
#pragma unroll
			for (int i = 0; i < AW / 2; i++)
				acc[i] = 0.f;
			auto step = [&](u32(&r)[16]) {
				int s = gch % NS;
				bar_wait(wt, bfull + 8 * s, (gch / NS) & 1);
				chunk_mma<NV, AW>(acc, r, sp0 + s * SB + XOFF, at, sb + s * SB);
				wg_commit();
				wg_wait<0>();
				__syncwarp();
				if (lane == 0) mbar_arrive(bempty + 8 * s);
				gch++;
			};
			if constexpr (W == 128) {
				for (int c = 0; c < KC; c += 2) {
					step(ra);
					step(rb_);
				}
			} else {
				for (int c = 0; c < KC; c += 2, gch++) {
					int s = gch % NS;
					bar_wait(wt, bfull + 8 * s, (gch / NS) & 1);
					chunk_mma<NV, AW>(acc, ra, sp0 + s * SB + NXW, at, sb + s * SB);
					wg_commit();
					chunk_mma<NV, AW>(acc, rb_, sp0 + s * SB + NPAIR + NXW, at, sb + s * SB + NPAIR);
					wg_commit();
					wg_wait<0>();
					__syncwarp();
					if (lane == 0) mbar_arrive(bempty + 8 * s);
				}
			}
			wg_wait<0>();
			__syncwarp();
			if (k > 0) bar_wait(wt, epe, (k - 1) & 1);
			int i4 = lane >> 3, t8 = lane & 7;
			int cb = (mode == 1 ? 128 * unit + half * 64 : 64 * unit + half * 128) + (warp % 4) * 16 + 8 * (i4 & 1);
			u32 base = su32(obuf) + ((8 * (i4 >> 1) + t8) * EST + cb) * 2;
			stage_bf16<AW>(base, EST * 2, acc);
			mbar_arrive(epf);
		};
		[&]<int... I>(std::integer_sequence<int, I...>) {
			((ntok <= 8 * (I + 1) && (tile(IC<8 * (I + 1)>{}), true)) || ...);
		}(std::make_integer_sequence<int, 16>{});
	}
#endif
}

}  // namespace sglang::muse_spark_prefill::dqf_up

namespace sglang::muse_spark_prefill {

void dqf_up_setup() {
	dqf::setup(dqf_up::SMEM, dqf_up::dqf_up_kernel);
}

void dqf_up_bank_maps(View wq13, View ws13, View wq2, View ws2, View maps) {
	using namespace dqf_up;
	bank_check(wq13, ws13, 8192);
	bank_check(wq2, ws2, 4096);
	RuntimeCheck(wq2.device().device_id == wq13.device().device_id, "bank devices");
	RuntimeCheck(maps.device().device_type == kDLCPU && maps.numel() == 4 * (i64)sizeof(TmaMap) && maps.is_contiguous(),
			"maps [4 * 128]");
	cuuint64_t rows = 32 * KC * 4;
	CUtensorMapDataType u32 = CU_TENSOR_MAP_DATA_TYPE_UINT32, u8 = CU_TENSOR_MAP_DATA_TYPE_UINT8;
	TmaMap bank[4];
	encode(&bank[0], u32, wq13.data_ptr(), {{256, 0, 256}, {32, 1024, 1}, {2, 32768, 2}, {rows, 65536, 4}}, "W13");
	encode(&bank[1], u32, wq2.data_ptr(), {{256, 0, 256}, {2, 1024, 2}, {16, 2048, 1}, {rows, 32768, 4}}, "W2");
	encode(&bank[2], u8, ws13.data_ptr(), {{128, 0, 128}, {32, 128, 1}, {2, 4096, 2}, {rows, 8192, 4}}, "W13 s");
	encode(&bank[3], u8, ws2.data_ptr(), {{128, 0, 128}, {2, 128, 2}, {16, 256, 1}, {rows, 4096, 4}}, "W2 s");
	std::memcpy(maps.data_ptr(), bank, sizeof(bank));
}

namespace dqf_up {
void same_gpu(View x, std::initializer_list<View> tensors) {
	for (View t : tensors)
		RuntimeCheck(x.device().device_type == kDLCUDA && t.device().device_type == kDLCUDA &&
										 t.device().device_id == x.device().device_id,
				"tensor device");
}
void launch(View x, View act, View maps, View counts, View starts, View gs13, const bf16_t* gs2, View err, View ctr,
		i64 grid_cap, i64 pdl, const Mbox& mb) {
	auto rows_ok = [](View t) {
		return t.ndim() == 2 && t.size(1) == 4096 && t.is_contiguous() && is_type<bf16_t>(t.dtype());
	};
	RuntimeCheck(rows_ok(x) && rows_ok(act) && x.size(0) == act.size(0), "x, act [rows, 4096]");
	RuntimeCheck(maps.device().device_type == kDLCPU && maps.numel() == 4 * (i64)sizeof(TmaMap), "dqf_up maps");
	RuntimeCheck(counts.numel() == 32 && starts.numel() == 32 && gs13.numel() == 32 && is_type<bf16_t>(gs13.dtype()) &&
									 is_type<int32_t>(counts.dtype()) && is_type<int32_t>(starts.dtype()) &&
									 is_type<int32_t>(ctr.dtype()) && is_type<int32_t>(err.dtype()) &&
									 ctr.numel() >= 2 + (x.size(0) + 127) / 128 && err.numel() >= 1,
			"counts, starts, globals, ctr, err");
	same_gpu(x, {act, counts, starts, gs13, err, ctr});
	if (g_sms == 0) dqf_up_setup();
	RuntimeCheck(x.device().device_id == g_silu_device, "silu_of device ", g_silu_device);
	Maps mp;
	TmaMap bank[4];
	std::memcpy(bank, maps.data_ptr(), sizeof(bank));
	for (int k = 0; k < 2; k++) {
		const View& t = k == 0 ? x : act;
		mp.x128[k] = make_map(t, 128);
		mp.x64[k] = make_map(t, 64);
		for (int j = 0; j < 3; j++)
			mp.xn[k][j] = make_map(t, 8 << j);
		mp.wq[k] = bank[k];
		mp.ws[k] = bank[2 + k];
	}
	int grid = g_sms;
	if (grid_cap > 0 && grid_cap < grid) grid = (int)grid_cap;
	LaunchKernel(grid, (NW + 4) * 32, x.device(), SMEM)
			.enable_pdl(pdl != 0)(dqf_up_kernel, mp, data_ptr<const int>(counts), data_ptr<const int>(starts),
					data_ptr<const bf16_t>(gs13), gs2, data_ptr<bf16_t>(act), data_ptr<bf16_t>(x), data_ptr<int>(ctr),
					data_ptr<int>(err), mb);
}
}  // namespace dqf_up

void dqf_up_run(
		View x, View act, View maps, View counts, View starts, View gs13, View err, View ctr, i64 grid_cap, i64 pdl) {
	dqf_up::launch(
			x, act, maps, counts, starts, gs13, dqf_up::data_ptr<const bf16_t>(gs13), err, ctr, grid_cap, pdl, dqf::Mbox{});
}

void dqf_up_run_mailbox(View x, View act, View maps, View counts, View starts, View gs13, View gs2, View slot_of,
		View ptrs, View ctl, i64 rank, View err, View ctr, i64 grid_cap, i64 pdl) {
	using namespace dqf_up;
	RuntimeCheck(slot_of.numel() >= x.size(0) && is_type<int32_t>(ctl.dtype()) && gs2.numel() == 32 &&
									 is_type<bf16_t>(gs2.dtype()),
			"slot_of, ctl, W2 globals");
	same_gpu(x, {gs2, slot_of, ctl});
	const Mbox mb = mailbox(ptrs, slot_of, ctl, rank);
	launch(x, act, maps, counts, starts, gs13, data_ptr<const bf16_t>(gs2), err, ctr, grid_cap, pdl, mb);
}

}  // namespace sglang::muse_spark_prefill
