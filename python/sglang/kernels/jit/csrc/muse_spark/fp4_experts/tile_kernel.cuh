// Routing and finalize of moe.muse_spark_norm_gather_experts (32 local experts, top 8, hidden 4096).
// The expert GEMMs of moe.muse_spark_norm_gather_experts (sm_90a) on stock's Marlin NVFP4 bank, read in place by TMA

#pragma once

#include "tile_common.cuh"

namespace sglang::muse_spark_prefill {

using namespace sglang::muse_spark_fp4_experts;

SGL_DEVICE float block_reduce_sum(float v) {
	__shared__ float warp_sums[8];
	int lane = threadIdx.x & 31;
	int wid = threadIdx.x >> 5;
	for (int off = 16; off > 0; off >>= 1)
		v += __shfl_down_sync(0xffffffffu, v, off);
	if (lane == 0) warp_sums[wid] = v;
	__syncthreads();
	if (wid == 0) {
		float w = lane < 8 ? warp_sums[lane] : 0.f;
		for (int off = 16; off > 0; off >>= 1)
			w += __shfl_down_sync(0xffffffffu, w, off);
		if (lane == 0) warp_sums[0] = w;
	}
	__syncthreads();
	float total = warp_sums[0];
	__syncthreads();
	return total;
}

template <bool kScale>
SGL_DEVICE void add_normed_row(
		float* acc, const bf16_t* src, const bf16_t* norm_w, float g, float route_w, float n, float eps) {
	float tmp[16];
	float ss = 0.f;
	for (int it = 0; it < 2; ++it) {
		int col = it * 2048 + (int)threadIdx.x * 8;
		uint4 d = *(const uint4*)(src + col);
		uint4 w = *(const uint4*)(norm_w + col);
		const bf16x2_t* dp = (const bf16x2_t*)&d;
		const bf16x2_t* wp = (const bf16x2_t*)&w;
		for (int i = 0; i < 4; ++i) {
			float2 dv = __bfloat1622float2(dp[i]);
			if (kScale) {
				dv.x = bfr(dv.x * g);
				dv.y = bfr(dv.y * g);
			}
			float2 wv = __bfloat1622float2(wp[i]);
			float a0 = dv.x * wv.x;
			float a1 = dv.y * wv.y;
			tmp[it * 8 + i * 2] = a0;
			tmp[it * 8 + i * 2 + 1] = a1;
			ss += a0 * a0 + a1 * a1;
		}
	}
	float total = block_reduce_sum(ss);
	float rstd = rsqrtf(total / n + eps);
	for (int i = 0; i < 16; ++i)
		acc[i] += tmp[i] * rstd * route_w;
}

SGL_DEVICE void store_row(bf16_t* dst, const float* acc) {
	for (int it = 0; it < 2; ++it) {
		int col = it * 2048 + (int)threadIdx.x * 8;
		bf16x2_t op[4];
		for (int i = 0; i < 4; ++i)
			op[i] = __floats2bfloat162_rn(acc[it * 8 + i * 2], acc[it * 8 + i * 2 + 1]);
		*(uint4*)(dst + col) = *(uint4*)op;
	}
}

// One CTA of 256 threads per token, 16 columns a thread (hidden 4096).
__global__ void post_norm_contig_direct_kernel(const bf16_t* __restrict__ down, const int* __restrict__ row_of,
		const float* __restrict__ weights, const bf16_t* __restrict__ norm_w, bf16_t* __restrict__ out, int tokens,
		int hidden, int topk, float eps, const int* __restrict__ ids, const __nv_bfloat16* __restrict__ gs) {
	int t = blockIdx.x;
	if (t >= tokens) return;
	float acc[16] = {};
	for (int s = 0; s < topk; ++s) {
		i64 slot = (i64)t * topk + s;
		int row = row_of[slot];
		if (row >= 0) {
			float route_w = weights[slot];
			float g = __bfloat162float(gs[ids[slot]]);
			add_normed_row<true>(acc, down + (i64)row * hidden, norm_w, g, route_w, (float)hidden, eps);
		}
	}
	store_row(out + (i64)t * hidden, acc);
}

// The mailbox's owner side (dqf_run_mailbox wrote the rows): one CTA of 256 threads per owned row t = first +
// blockIdx.x, once every rank's W2 posted this call's epoch in flags; then post_norm_contig_direct_kernel's sum over
// all 8 routes (box rows already carry W2's global scale). Rows t >= tokens are the shard's padding: zeros.
__global__ void mbox_post_norm_kernel(const bf16_t* box, const int* flags, const int* __restrict__ ctl,
		const int* __restrict__ ids, const float* __restrict__ weights, const bf16_t* __restrict__ norm_w,
		bf16_t* __restrict__ out, int tokens, int first, int world, float eps, int* err) {
	int i = blockIdx.x, t = first + i;
	if ((int)threadIdx.x < world) {
		int e = ctl[1], v;
		u64 t0 = globaltimer_ns();
		do {
			asm volatile("ld.acquire.sys.global.b32 %0, [%1];" : "=r"(v) : "l"(flags + threadIdx.x) : "memory");
		} while ((int)((unsigned)v - (unsigned)e) < 0 && globaltimer_ns() - t0 < 5000000000ull);
		if ((int)((unsigned)v - (unsigned)e) < 0) atomicAdd(err, 1);
	}
	__syncthreads();
	float acc[16] = {};
	for (int s = 0; t < tokens && s < 8; ++s) {
		i64 slot = (i64)t * 8 + s;
		int id = ids[slot];
		if (id < 0 || id >= 256) continue;
		add_normed_row<false>(acc, box + ((i64)i * 8 + s) * 4096, norm_w, 0.f, weights[slot], 4096.f, eps);
	}
	store_row(out + (i64)i * 4096, acc);
}

// part[block][32]: each route_part_kernel CTA's per-expert counts; route_scan_kernel's lane e sums expert e's.
constexpr int ROUTE_PER_BLOCK = 2048;
__global__ void route_part_kernel(const int* __restrict__ ids, const float* __restrict__ scores,
		const int* __restrict__ emap, int* __restrict__ local_ids, float* __restrict__ weights, int* __restrict__ part,
		int total) {
	__shared__ int hist[32];
	__shared__ int map[256];
	for (int i = threadIdx.x; i < 256; i += blockDim.x)
		map[i] = emap[i];
	if (threadIdx.x < 32) hist[threadIdx.x] = 0;
	__syncthreads();
	int lo = blockIdx.x * ROUTE_PER_BLOCK, hi = min(total, lo + ROUTE_PER_BLOCK);
	for (int i = lo + (int)threadIdx.x; i < hi; i += blockDim.x) {
		long long g = (long long)ids[i];
		int e = (g >= 0 && g < 256) ? map[g] : -1;
		local_ids[i] = e;
		weights[i] = scores[i];
		if (e >= 0 && e < 32) atomicAdd(&hist[e], 1);
	}
	__syncthreads();
	if (threadIdx.x < 32) part[blockIdx.x * 32 + threadIdx.x] = hist[threadIdx.x];
}
__global__ void route_scan_kernel(
		const int* __restrict__ part, int nblk, int* __restrict__ ints, int* __restrict__ ctr) {
	int e = threadIdx.x;
	int c = 0;
	for (int b = 0; b < nblk; ++b)
		c += part[b * 32 + e];
	int pad = (c + 127) / 128 * 128;
	int incl = warp_prefix_sum(pad, e, 0xffffffffu);
	ints[e] = c;
	ints[32 + e] = 0;
	ints[64 + e] = incl - pad;
	if (e < 2) ctr[e] = 0;
}

void route_cuda(View ids, View scores, View emap, View local_ids, View weights, View ints, View part, View ctr) {
	using namespace host;
	RuntimeCheck(ids.ndim() == 2 && ids.size(1) == 8 && ids.is_contiguous(), "ids [T, 8]");
	RuntimeCheck(scores.ndim() == 2 && scores.size(0) == ids.size(0) && scores.size(1) == 8 && scores.is_contiguous(),
			"scores [T, 8]");
	RuntimeCheck(emap.numel() == 256 && is_type<int32_t>(emap.dtype()) && emap.is_contiguous(), "map [256]");
	RuntimeCheck(local_ids.numel() == ids.numel() && is_type<int32_t>(local_ids.dtype()), "local ids");
	RuntimeCheck(weights.numel() == ids.numel() && is_type<float>(weights.dtype()), "weights");
	RuntimeCheck(ints.numel() == 96 && is_type<int32_t>(ints.dtype()) && ctr.numel() >= 2, "ints, ctr");
	int total = (int)ids.numel();
	int nblk = (total + ROUTE_PER_BLOCK - 1) / ROUTE_PER_BLOCK;
	RuntimeCheck(nblk >= 1 && part.numel() >= nblk * 32 && is_type<int32_t>(part.dtype()), "part");
	RuntimeCheck(is_type<int32_t>(ids.dtype()) && is_type<float>(scores.dtype()), "ids, scores dtype");
	int* pt = data_ptr<int>(part);
	LaunchKernel(nblk, 256, ids.device())(route_part_kernel, data_ptr<const int>(ids), data_ptr<const float>(scores),
			data_ptr<const int>(emap), data_ptr<int>(local_ids), data_ptr<float>(weights), pt, total);
	LaunchKernel(1, 32, ids.device())(route_scan_kernel, pt, nblk, data_ptr<int>(ints), data_ptr<int>(ctr));
}

void post_norm_contig_direct_scaled_cuda(
		View down, View row_of, View weights, View norm_w, View out, double eps, View ids, View gs) {
	using namespace host;
	RuntimeCheck(out.size(1) == 4096, "hidden 4096");
	RuntimeCheck(gs.numel() == 32 && is_type<bf16_t>(gs.dtype()), "norm globals");
	int tokens = (int)out.size(0);
	LaunchKernel(tokens, 256, out.device())(post_norm_contig_direct_kernel, data_ptr<const bf16_t>(down),
			data_ptr<const int>(row_of), data_ptr<const float>(weights), data_ptr<const bf16_t>(norm_w),
			data_ptr<bf16_t>(out), tokens, 4096, (int)row_of.size(1), (float)eps, data_ptr<const int>(ids),
			data_ptr<const bf16_t>(gs));
}

}  // namespace sglang::muse_spark_prefill

namespace sglang::muse_spark_prefill::dqf {

constexpr int ST = 4, XS = 256 * 128, WSB = 4608, WQ = 4096, SB = 37888, KB = 64;
constexpr int EPR = 272, EPB = 256 * EPR, TR = 4, SMEM = ST * SB + EPB + 1024 + 1024;

template <bool kWatchErr>
SGL_DEVICE bool mbar_wait_or_abort(u32 a, u32 ph, volatile int* abort_flag, int* err) {
	if (*abort_flag) return false;
	u64 t0 = 0;
	for (u32 it = 0;; ++it) {
		if (mbar_test(a, ph)) return true;
		if ((it & 63) == 0) {
			u64 t = globaltimer_ns();
			if (t0 == 0) {
				t0 = t;
			} else if (t - t0 > 5000000000ull) {
				*abort_flag = 1;
				atomicAdd(err, 1);
				return false;
			}
			if (*abort_flag || (kWatchErr && *(volatile int*)err != abort_flag[1])) {
				*abort_flag = 1;
				return false;
			}
		}
	}
}
SGL_DEVICE u32 desc_lo(u32 saddr) {
	return ((saddr & 0x3FFFF) >> 4) | (1u << 16);
}
SGL_DEVICE u64 desc64(u32 lo) {
	u64 d;
	asm("mov.b64 %0, {%1, %2};" : "=l"(d) : "r"(lo), "r"((1024u >> 4) | (1u << 30)));
	return d;
}
template <int NT>
SGL_DEVICE void accf(float* c) {
	if constexpr (NT == 256) {
		asm volatile("" : FP4_ACC(256)::"memory");
	} else if constexpr (NT == 192) {
		asm volatile("" : FP4_ACC(192)::"memory");
	} else if constexpr (NT == 128) {
		asm volatile("" : FP4_ACC(128)::"memory");
	} else {
		asm volatile("" : FP4_ACC(64)::"memory");
	}
}

template <int NT, int MODE, int MW>
SGL_DEVICE void run_tile(u8* smem, u64* full, u64* empty, u64* epf, u64* epe, volatile int* abort_flag, int* err,
		int& it, int ti, int c, int w, int lane) {
	static_assert(MW == 1 || NT * MW == 256);
	constexpr int KG = MW == 1 ? 1 : 4, XM = XS / MW, QJ = 1024 * MW, SJ = 128 * MW, EPRM = 256 * MW + 16;
	float acc[MW][NT / 2] = {};
	for (int t = 0; t < MW; ++t)
		accf<NT>(acc[t]);
	int pend = -1;
	u32 ssel = 0x4040u | ((2u + (w & 1)) << 8) | (u32)(w & 1);
	int qoff = (MODE == 0 ? c * 512 * MW : c * 512) + lane * 16 + w * 4;
	int soff = WQ * MW + (MODE == 0 ? c * 64 * MW : c * 64) + (lane >> 2) * 8 + (w >> 1) * 4;
	for (int kb = 0; kb < KB; ++kb, ++it) {
		int s = it % ST;
		mbar_wait_or_abort<false>(su32(&full[s]), (it / ST) & 1, abort_flag, err);
		const u8* sw = smem + s * SB + XM;
		u32 dlo = desc_lo(su32(smem + s * SB));
#pragma unroll
		for (int t = 0; t < MW; ++t) {
			int tq = MODE == 0 ? t * 512 : t * 1024, ts = MODE == 0 ? t * 64 : t * 128;
			u32 wd[4], sp[4];
			for (int j = 0; j < 4; ++j) {
				wd[j] = *(const u32*)(sw + qoff + tq + j * QJ);
				sp[j] = j ? sp[0] : sc2(__byte_perm(*reinterpret_cast<const u32*>(sw + soff + ts + (lane & 3) * SJ), 0, ssel));
			}
			for (int g = 0; g < 4; g += KG) {
				u32 a[4][4];
				for (int j = g; j < g + KG; ++j)
					dec4(wd[j], sp[j], a[j]);
				wg_fence();
				for (int j = g; j < g + KG; ++j)
					wg_mma<NT>(acc[t], a[j], desc64(dlo + 2 * j));
				wg_commit();
				wg_wait<1>();
				if (t == 0 && g == 0 && pend >= 0 && lane == 0) mbar_arrive(su32(&empty[pend]));
			}
		}
		pend = s;
	}
	wg_wait<0>();
	if (lane == 0) mbar_arrive(su32(&empty[pend]));
	for (int t = 0; t < MW; ++t)
		accf<NT>(acc[t]);
	if (ti > 0) mbar_wait_or_abort<false>(su32(epe), (ti - 1) & 1, abort_flag, err);
	int mi = lane >> 3;
	u32 sa = su32(smem + ST * SB + ((lane & 7) + 8 * (mi >> 1)) * EPRM + 128 * c + 32 * w + 16 * (mi & 1));
	for (int t = 0; t < MW; ++t) {
		stage_bf16<NT>(sa + 256 * t, EPRM, acc[t]);
	}
	mbar_arrive(su32(epf));
}

SGL_DEVICE int tail_lmw(int r) {
	return r > 128 ? 0 : (r > 64 ? 1 : 2);
}
SGL_DEVICE int tail_cap(int np, int grid, int lrule, int nrb) {
	if (lrule >= 0) return lrule < 2 ? lrule : 2;
	if (lrule == -2) {
		int t = np * 64;
		return t >= 8 * grid ? 2 : (10 * t >= 33 * grid ? 1 : 0);
	}
	int t = np * nrb;
	return 10 * (t >> 2) >= 19 * grid ? 2 : (10 * (t >> 1) >= 19 * grid ? 1 : 0);
}

SGL_DEVICE void tile_of(const int* pre, const int* ord, const int* pp, int np, const int* __restrict__ counts, int nrb,
		int lcap, int T, int& e, int& nb, int& rb, int& nt, int& lmw) {
	int F = pre[32];
	if (T < F) {
		e = 0;
		while (e < 31 && pre[e + 1] <= T)
			++e;
		int loc = T - pre[e];
		nb = loc / nrb;
		rb = loc - nb * nrb;
		nt = 256;
		lmw = 0;
	} else {
		int loc = T - F;
		int p = 0;
		while (p + 1 < np && pp[p + 1] <= loc)
			++p;
		e = ord[p];
		nb = counts[e] >> 8;
		nt = counts[e] & 255;
		lmw = min(tail_lmw(nt), lcap);
		rb = (loc - pp[p]) << lmw;
	}
}

template <int MODE>
__global__ void __launch_bounds__(384, 1) dqf_gemm(const __grid_constant__ TmaMap tx, const __grid_constant__ TmaMap tq,
		const __grid_constant__ TmaMap tsc, const __grid_constant__ TmaMap tx2, const __grid_constant__ TmaMap tx4,
		const __grid_constant__ TmaMap tq2, const __grid_constant__ TmaMap ts2, const __grid_constant__ TmaMap tq4,
		const __grid_constant__ TmaMap ts4, const int* __restrict__ counts, const int* __restrict__ starts,
		const bf16_t* __restrict__ gs, bf16_t* __restrict__ out, int nrb, int ldo, int* __restrict__ err,
		int* __restrict__ tile_ctr, int lrule, const __grid_constant__ Mbox mb) {
	extern __shared__ u8 smem_raw[];
	u8* smem = smem_raw + ((1024u - (su32(smem_raw) & 1023u)) & 1023u);
	u64 *full = (u64*)(smem + ST * SB + EPB), *empty = full + ST, *epf = empty + ST, *epe = epf + 1;
	u64 *tfull = epe + 1, *tempty = tfull + TR;
	int *pre = (int*)(tempty + TR), *ord = pre + 33, *ntot = ord + 32;
	volatile int *tslot = ntot + 1, *abort_flag = tslot + TR;
	int *pp = (int*)(abort_flag + 2), *npart = pp + 33;
	int tid = threadIdx.x, wg = tid >> 7, lc = 0;
	if (tid < 32) {
		unsigned fm = 0xffffffffu;
		int c = counts[tid], f = (c >> 8) * nrb, r = c & 255;
		int incl = warp_prefix_sum(f, tid, fm);
		pre[tid] = incl - f;
		int rank = 0;
		for (int j = 0; j < 32; ++j) {
			int rj = __shfl_sync(fm, r, j);
			rank += (rj > r) || (rj == r && j < tid);
		}
		int np = __popc(__ballot_sync(fm, r > 0));
		if (r > 0) ord[rank] = tid;
		__syncwarp();
		lc = tail_cap(np, (int)gridDim.x, lrule, nrb);
		int lme = __shfl_sync(fm, r > 0 ? tail_lmw(r) : 0, tid < np ? ord[tid] : 0);
		int qv = tid < np ? nrb >> min(lme, lc) : 0;
		int qi = warp_prefix_sum(qv, tid, fm);
		if (tid < np) pp[tid] = qi - qv;
		if (tid == 31) {
			pre[32] = incl;
			pp[np] = qi;
			*npart = np;
			*ntot = incl + qi;
		}
	}
	if (tid == 0) {
		*abort_flag = 0;
		abort_flag[1] = *(volatile int*)err;
		tma_prefetch(&tx);
		tma_prefetch(&tq);
		tma_prefetch(&tsc);
		if (lc > 0) {
			tma_prefetch(&tx2);
			tma_prefetch(&tq2);
			tma_prefetch(&ts2);
		}
		if (lc > 1) {
			tma_prefetch(&tx4);
			tma_prefetch(&tq4);
			tma_prefetch(&ts4);
		}
		for (int i = 0; i < ST; ++i) {
			mbar_init(su32(&full[i]), 1);
			mbar_init(su32(&empty[i]), 8);
		}
		mbar_init(su32(epf), 256);
		mbar_init(su32(epe), 96);
		for (int i = 0; i < TR; ++i) {
			mbar_init(su32(&tfull[i]), 1);
			mbar_init(su32(&tempty[i]), 11);
		}
		asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
	}
	__syncthreads();
	int total = *ntot, np = *npart, lcap = tail_cap(np, (int)gridDim.x, lrule, nrb), lane = tid & 31;

	if (wg == 0) {
		asm volatile("setmaxnreg.dec.sync.aligned.u32 56;");
		if (tid == 0) {
			u64 pf = evict_first_policy(), pl = evict_last_policy();
			int it = 0;
			for (int ti = 0;; ++ti) {
				if (*abort_flag) {
					drain_full(su32(full), it);
					break;
				}
				int T = atomicAdd(tile_ctr, 1);
				if (T >= total) T = -1;
				int sl = ti % TR;
				if (ti >= TR && !mbar_wait_or_abort<true>(su32(&tempty[sl]), ((ti / TR) - 1) & 1, abort_flag, err)) {
					drain_full(su32(full), it);
					break;
				}
				tslot[sl] = T;
				mbar_arrive(su32(&tfull[sl]));
				if (T < 0) break;
				int e, nb, rb, nt, lmw;
				tile_of(pre, ord, pp, np, counts, nrb, lcap, T, e, nb, rb, nt, lmw);
				int row0 = starts[e] + nb * 256;
				int slab0 = e * (KB * 4);
				const TmaMap* mx = lmw ? (lmw == 1 ? &tx2 : &tx4) : &tx;
				const TmaMap* mq = lmw == 1 ? &tq2 : &tq4;
				const TmaMap* ms = lmw == 1 ? &ts2 : &ts4;
				u32 xb = (u32)XS >> lmw, wq = (u32)WQ << lmw;
				for (int kb = 0; kb < KB; ++kb, ++it) {
					int s = it % ST, k4 = slab0 + 4 * kb;
					if (it >= ST && !mbar_wait_or_abort<false>(su32(&empty[s]), ((it / ST) - 1) & 1, abort_flag, err)) break;
					u32 fb = su32(&full[s]);
					u32 dw = su32(smem + s * SB) + xb;
					mbar_arrive_expect(fb, xb + ((u32)WSB << lmw));
					tma2d(su32(smem + s * SB), mx, kb * 64, row0, fb, pl);
					if (MODE == 0 && lmw) {
						tma4d(dw, mq, 0, rb >> 1, 0, k4, fb, pf);
						tma4d(dw + wq, ms, 0, rb >> 1, 0, k4, fb, pf);
					} else if (lmw) {
						tma3d(dw, mq, 0, rb, k4, fb, pf);
						tma3d(dw + wq, ms, 0, rb, k4, fb, pf);
					} else if (MODE == 0) {
						tma3d(dw, &tq, rb * 128, 0, k4, fb, pf);
						tma3d(dw + wq, &tsc, rb * 64, 0, k4, fb, pf);
					} else {
						tma2d(dw, &tq, rb * 256, k4, fb, pf);
						tma2d(dw + wq, &tsc, rb * 128, k4, fb, pf);
					}
				}
			}
		}
		if (tid < 32) {
			__syncwarp();
			return;
		}
		int te = tid - 32;
		for (int ti = 0;; ++ti) {
			int sl = ti % TR;
			bool ok = __all_sync(0xffffffffu, mbar_wait_or_abort<true>(su32(&tfull[sl]), (ti / TR) & 1, abort_flag, err));
			int T = tslot[sl];
			__syncwarp();
			if (lane == 0) mbar_arrive(su32(&tempty[sl]));
			if (!ok || T < 0) break;
			int e, nb, rb, nt, lmw;
			tile_of(pre, ord, pp, np, counts, nrb, lcap, T, e, nb, rb, nt, lmw);
			int row0 = starts[e] + nb * 256;
			if (!__all_sync(0xffffffffu, mbar_wait_or_abort<true>(su32(epf), ti & 1, abort_flag, err) && !*abort_flag)) break;
			epilogue_tile<MODE>(smem + ST * SB, te, e, rb, row0, nt, lmw, gs, out, ldo, mb);
			mbar_arrive(su32(epe));
		}
		if (MODE == 1 && mb.slot_of) mbox_done(mb, te, [] { asm volatile("bar.sync 3, 96;" ::: "memory"); });
		return;
	}

	asm volatile("setmaxnreg.inc.sync.aligned.u32 224;");
	int u = tid - 128, c = u >> 7, w = (u >> 5) & 3, it = 0;
	for (int ti = 0;; ++ti) {
		int sl = ti % TR;
		bool ok = mbar_wait_or_abort<true>(su32(&tfull[sl]), (ti / TR) & 1, abort_flag, err);
		int T = tslot[sl];
		__syncwarp();
		if (lane == 0) mbar_arrive(su32(&tempty[sl]));
		if (any_of<2, 256>(!ok)) break;
		if (T < 0) break;
		int e, nb, rb, nt, lmw;
		tile_of(pre, ord, pp, np, counts, nrb, lcap, T, e, nb, rb, nt, lmw);
		int qn = (nt + 63) >> 6;
#define FP4_RUN_TILE(NT, MW) run_tile<NT, MODE, MW>(smem, full, empty, epf, epe, abort_flag, err, it, ti, c, w, lane)
		if (lmw == 2)
			FP4_RUN_TILE(64, 4);
		else if (lmw == 1)
			FP4_RUN_TILE(128, 2);
		else if (qn >= 4)
			FP4_RUN_TILE(256, 1);
		else if (qn == 3)
			FP4_RUN_TILE(192, 1);
		else if (qn == 2)
			FP4_RUN_TILE(128, 1);
		else
			FP4_RUN_TILE(64, 1);
#undef FP4_RUN_TILE
	}
}

void make_bank_maps(View wq, View ws, i64 mode, TmaMap* bank) {
	cuuint64_t rows = (cuuint64_t)wq.size(0) * wq.size(1);
	cuuint64_t qw = (cuuint64_t)wq.size(2), sb = (cuuint64_t)ws.size(2);
	CUtensorMapDataType u32 = CU_TENSOR_MAP_DATA_TYPE_UINT32, u8 = CU_TENSOR_MAP_DATA_TYPE_UINT8;
	void *q = wq.data_ptr(), *s = ws.data_ptr();
	if (mode == 0) {
		encode(&bank[0], u32, q, {{qw / 2, 0, 128}, {2, qw / 2 * 4, 2}, {rows, qw * 4, 4}}, "codes");
		encode(&bank[1], u8, s, {{sb / 2, 0, 64}, {2, sb / 2, 2}, {rows, sb, 4}}, "scales");
	} else {
		encode(&bank[0], u32, q, {{qw, 0, 256}, {rows, qw * 4, 4}}, "codes");
		encode(&bank[1], u8, s, {{sb, 0, 128}, {rows, sb, 4}}, "scales");
	}
	for (cuuint32_t mw = 2; mw <= 4; mw += 2) {
		TmaMap* m = bank + mw;
		if (mode == 0) {
			encode(
					m, u32, q, {{256, 0, 256}, {qw / 512, 1024, mw / 2}, {2, qw / 2 * 4, 2}, {rows, qw * 4, 4}}, "M-wide codes");
			encode(m + 1, u8, s, {{128, 0, 128}, {sb / 256, 128, mw / 2}, {2, sb / 2, 2}, {rows, sb, 4}}, "M-wide scales");
		} else {
			encode(m, u32, q, {{256, 0, 256}, {qw / 256, 1024, mw}, {rows, qw * 4, 4}}, "M-wide codes");
			encode(m + 1, u8, s, {{128, 0, 128}, {sb / 128, 128, mw}, {rows, sb, 4}}, "M-wide scales");
		}
	}
}

}  // namespace sglang::muse_spark_prefill::dqf

namespace sglang::muse_spark_prefill {

void dqf_setup() {
	dqf::setup(dqf::SMEM, dqf::dqf_gemm<0>, dqf::dqf_gemm<1>);
}

void dqf_bank_maps(View wq, View ws, i64 mode, View maps) {
	using namespace dqf;
	bank_check(wq, ws, mode == 0 ? 8192 : 4096);
	RuntimeCheck(maps.device().device_type == kDLCPU && maps.numel() == 6 * (i64)sizeof(TmaMap) && maps.is_contiguous(),
			"maps [6 * 128]");
	TmaMap bank[6];
	make_bank_maps(wq, ws, mode, bank);
	std::memcpy(maps.data_ptr(), bank, sizeof(bank));
}

static void dqf_launch(View x, View maps, View counts, View starts, View gs, bf16_t* out, int ldo, i64 mode, View err,
		View ctr, i64 grid_cap, i64 lrule, const dqf::Mbox& mb) {
	using namespace dqf;
	RuntimeCheck(x.size(1) == 4096 && x.stride(1) == 1, "K 4096");
	RuntimeCheck(maps.device().device_type == kDLCPU && maps.numel() == 6 * (i64)sizeof(TmaMap), "dqf maps");
	RuntimeCheck(gs.numel() == 32 && is_type<bf16_t>(gs.dtype()), "dqf globals");
	i64 nn = mode == 0 ? 8192 : 4096;
	if (g_sms == 0) dqf_setup();
	RuntimeCheck(x.device().device_id == g_silu_device, "silu_of device ", g_silu_device);
	TmaMap tx = make_map(x, 256), tx2 = make_map(x, 128), tx4 = make_map(x, 64);
	TmaMap bm[6];
	std::memcpy(bm, maps.data_ptr(), sizeof(bm));
	int grid = g_sms;
	if (grid_cap > 0 && grid_cap < grid) grid = (int)grid_cap;
	int nrb = (int)(nn / 128);
	const bf16_t* g = data_ptr<const bf16_t>(gs);
	auto kern = mode == 0 ? dqf_gemm<0> : dqf_gemm<1>;
	LaunchKernel(grid, 384, x.device(), SMEM)(kern, tx, bm[0], bm[1], tx2, tx4, bm[2], bm[3], bm[4], bm[5],
			data_ptr<const int>(counts), data_ptr<const int>(starts), g, out, nrb, ldo, data_ptr<int>(err),
			data_ptr<int>(ctr) + mode, (int)lrule, mb);
}

void dqf_run_mapped(View x, View maps, View counts, View starts, View gs, View out, i64 mode, View err, View ctr,
		i64 grid_cap, i64 lrule) {
	host::RuntimeCheck(out.size(1) == 4096, "N 4096");
	dqf::Mbox mb{};
	dqf_launch(
			x, maps, counts, starts, gs, data_ptr<bf16_t>(out), (int)out.stride(0), mode, err, ctr, grid_cap, lrule, mb);
}

void dqf_run_mailbox(View x, View maps, View counts, View starts, View gs, View slot_of, View ptrs, View ctl, i64 rank,
		View err, View ctr, i64 grid_cap, i64 lrule) {
	const dqf::Mbox mb = dqf::mailbox(ptrs, slot_of, ctl, rank);
	dqf_launch(x, maps, counts, starts, gs, nullptr, 0, 1, err, ctr, grid_cap, lrule, mb);
}

void mbox_post_norm_cuda(
		View box, View flags, View ctl, View ids, View weights, View norm_w, View out, double eps, i64 first, View err) {
	using namespace host;
	RuntimeCheck(out.size(1) == 4096 && box.size(0) >= 8 * out.size(0), "out, box");
	RuntimeCheck(ids.ndim() == 2 && ids.size(1) == 8 && is_type<int32_t>(ids.dtype()) &&
									 is_type<float>(weights.dtype()) && weights.numel() == ids.numel(),
			"ids, weights");
	int rows = (int)out.size(0);
	if (rows == 0) return;
	LaunchKernel(rows, 256, out.device())(mbox_post_norm_kernel, data_ptr<const bf16_t>(box), data_ptr<const int>(flags),
			data_ptr<const int>(ctl), data_ptr<const int>(ids), data_ptr<const float>(weights),
			data_ptr<const bf16_t>(norm_w), data_ptr<bf16_t>(out), (int)ids.size(0), (int)first, (int)flags.numel(),
			(float)eps, data_ptr<int>(err));
}

}  // namespace sglang::muse_spark_prefill
