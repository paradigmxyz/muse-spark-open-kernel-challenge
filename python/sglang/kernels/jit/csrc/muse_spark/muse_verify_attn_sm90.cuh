// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Patrick Steele <p@psteele.net>, <patrick@hyperprior.net>
// Licensed under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0).

// SM90 attention for speculative-decoding verify: 8 draft rows per request, 16 query and 2 KV heads of dim 64 per rank,
// FP8 E4M3 KV cache. E4M3 WGMMA, an FP32 online softmax over the kernel's own key splits, an FP32 combine and one BF16
// rounding; it stands in for FA3's flash_attn_with_kvcache on those calls (FP32 sums in another order: P tiles are
// rounded to E4M3 against each split's running maximum). With a draft tree, a row reads only its ancestors' keys.
// Other shapes, GPUs and options (LSE, softcap, cascade, SWA spec metadata) keep FA3. The combine kernel is launched
// after the split kernel on the same stream and reads every split of a request.

#pragma once
#include <sgl_kernel/utils.cuh>

#include <algorithm>

#include <cute/arch/mma_sm90_gmma.hpp>
#include <cute/arch/mma_sm90_gmma_ext.hpp>

#include "host_helpers.cuh"

namespace sglang::muse_verify_attn {
using muse_host::TensorView;
enum : int {
	kHeadDim = 64,
	kGroup = 8,
	kTokens = 8,
	kQueryHeads = 16,
	kRows = 128,
	kThreads = 384,
	kTile = 128,
	kRowBytes = 128,
	kStageBytes = kTile * kRowBytes,
	kStages = 4,
	kVtStages = 2,
	kMaxSplits = 256,
};
constexpr int kVtBytes = kHeadDim * kTile;
struct Params {
	const uint8_t *query, *keys, *values;
	const int32_t *page_table, *lengths, *parents;
	float *partial, *lse;
	__nv_bfloat16* output;
	int64_t kv_stride, page_stride;
	int pages, splits, window;
	float scale_log2;
};
SGL_DEVICE void arrive(uint32_t b) {
	asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(b) : "memory");
}
SGL_DEVICE void wait(uint32_t b, uint32_t p) {
	asm volatile("{\n.reg .pred p;\nW:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W;\n}" ::"r"(b),
							 "r"(p)
							 : "memory");
}
SGL_DEVICE void fence_async() {
	asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}
SGL_DEVICE float ex2(float x) {
	float r;
	asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
	return r;
}
SGL_DEVICE float lg2(float x) {
	float r;
	asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
	return r;
}
SGL_DEVICE float rcp(float x) {
	float r;
	asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
	return r;
}
SGL_DEVICE float fmul(float a, float b) {
	float r;
	asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
	return r;
}
SGL_DEVICE float fadd(float a, float b) {
	float r;
	asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
	return r;
}
SGL_DEVICE float ffma(float a, float b, float c) {
	float r;
	asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c));
	return r;
}
SGL_DEVICE uint32_t pack_e4m3(float x0, float x1, float x2, float x3) {
	uint32_t packed;
	asm("{\n.reg .b16 l, h;"
			"\ncvt.rn.satfinite.e4m3x2.f32 l, %2, %1;"
			"\ncvt.rn.satfinite.e4m3x2.f32 h, %4, %3;"
			"\nmov.b32 %0, {l, h};"
			"\n}"
			: "=r"(packed)
			: "f"(x0), "f"(x1), "f"(x2), "f"(x3));
	return packed;
}
SGL_DEVICE uint64_t descriptor(uint32_t address) {
	return ((address & 0x3FFFF) >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}
template <int N>
SGL_DEVICE void wgmma_wait(float (&accum)[N]) {
	cute::warpgroup_commit_batch();
	cute::warpgroup_wait<0>();
#pragma unroll
	for (int i = 0; i < N; ++i)
		asm volatile("" : "+f"(accum[i])::"memory");
}
template <int N, typename Operand>
SGL_DEVICE void wgmma(float (&accum)[N], const Operand& left, uint64_t right, int accumulate) {
	namespace gmma = cute::SM90::GMMA;
	auto scale = static_cast<gmma::ScaleOut>(accumulate != 0);
	[&]<size_t... I>(std::index_sequence<I...>) {
		if constexpr (N == 64) {
			using Op = gmma::MMA_64x128x32_F32E4M3E4M3_SS_TN<>;
			Op::fma(left, right, accum[I]..., scale);
		} else {
			using Op = gmma::MMA_64x64x32_F32E4M3E4M3_RS_TN<>;
			Op::fma(left[0], left[1], left[2], left[3], right, accum[I]..., scale);
		}
	}(std::make_index_sequence<N>{});
}
struct Layout {
	enum : int {
		kPageDepth = 8,
		kV = kStages * kStageBytes,
		kVt = 2 * kV,
		kQ = kVt + 2 * kVtStages * kVtBytes,
		kPages = kQ + kRows * kHeadDim,
		kBarriers = kPages + kPageDepth * kTile * 4,
		kSaved = kBarriers + (4 * kStages + 4 * kVtStages) * 8,
		kBytes = kSaved + 36 * 256 * 4 + 1024,
	};
	static __device__ uint32_t barrier(uint32_t base, int kind, int stage) {
		return base + kBarriers + 8 * (kind * kStages + stage);
	}
	static __device__ uint32_t vt_barrier(uint32_t base, int head, int stage, int empty) {
		return base + kBarriers + 8 * (4 * kStages + 2 * (head * kVtStages + stage) + empty);
	}
};
SGL_DEVICE int request_splits(const Params& args, int req) {
	int length = args.lengths[req];
	int first = args.window < 0 ? 0 : max(0, length - kTokens - args.window) / kTile;
	return min(max(0, (length + kTile - 1) / kTile - first), args.splits);
}
struct Tiles {
	int length, last_query, first_key, begin, end, count;
	__device__ Tiles(const Params& args, int req, int split) {
		length = args.lengths[req];
		last_query = length - kTokens;
		first_key = args.window < 0 ? 0 : max(0, last_query - args.window);
		int first = first_key / kTile;
		int tiles = max(0, (length + kTile - 1) / kTile - first);
		begin = first + int(int64_t(tiles) * split / args.splits);
		end = first + int(int64_t(tiles) * (split + 1) / args.splits);
		count = end - begin;
	}
	__device__ int key(int step) const {
		return (begin + step) * kTile;
	}
};
struct Plan {
	int count, tail, steps, cut, skip;
	bool sec, fork;
	__device__ int local(int s) const {
		return s < count ? s : tail + s - count;
	}
	__device__ bool side(int s) const {
		return sec || s >= count;
	}
	__device__ unsigned rows(int s) const {
		unsigned m = (1u << cut) - 1;
		return !fork ? 255u : side(s) ? 255u ^ m : m;
	}
};
__device__ void load(const Params& args, const Tiles& tiles, const Plan& plan, int req, uint32_t base) {
	int warp = threadIdx.x / 32, lane = threadIdx.x % 32, chunk = lane % 8, row = 4 * warp + lane / 8;
	const int32_t* pages = args.page_table + req * args.page_stride;
	int fetch_end = min(tiles.length, args.pages);
	auto ring = [&](int step, int token) {
		return base + Layout::kPages + ((((step % Layout::kPageDepth) * kTile + token)) << 2);
	};
	auto fetch = [&](int step) {
		for (int entry = lane; entry < 64 && step < plan.steps; entry += 32) {
			int token = 8 * (entry / 4) + 4 * warp + entry % 4;
			int pos = tiles.key(plan.local(step)) + token;
			if (plan.side(step) && pos >= tiles.last_query + plan.cut - plan.skip && pos < fetch_end) {
				pos += plan.skip;
				if (pos >= tiles.length) pos = tiles.last_query;
			}
			if (pos >= tiles.first_key && pos < fetch_end)
				asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(ring(step, token)), "l"(pages + pos) : "memory");
			else
				asm volatile("st.shared.s32 [%0], -1;" ::"r"(ring(step, token)) : "memory");
		}
	};
	for (int i = 0; i < Layout::kPageDepth; ++i)
		fetch(i);
	__syncthreads();
	asm volatile("cp.async.wait_all;" ::: "memory");
	__syncwarp();
	uint32_t dest = row * kRowBytes + ((chunk ^ row) << 4);
	for (int step = 0; step < plan.steps; ++step) {
		int stage = step % kStages;
		if (step >= Layout::kPageDepth) asm volatile("cp.async.wait_group %0;" ::"n"(Layout::kPageDepth - 1) : "memory");
		__syncwarp();
		int slot[16];
#pragma unroll
		for (int r = 0; r < 16; ++r)
			asm volatile("ld.shared.s32 %0, [%1];" : "=r"(slot[r]) : "r"(ring(step, 8 * r + row)) : "memory");
		__syncwarp();
#pragma unroll
		for (int cache = 0; cache < 2; ++cache) {
			const uint8_t* source = (cache ? args.values : args.keys) + chunk * 16;
			wait(Layout::barrier(base, 2 * cache + 1, stage), ((step / kStages) & 1) ^ 1);
#pragma unroll
			for (int r = 0; r < 16; ++r)
				asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(
												 base + cache * Layout::kV + stage * kStageBytes + r * 1024 + dest),
										 "l"(source + max(slot[r], 0) * args.kv_stride),
										 "r"(slot[r] >= 0 ? 16 : 0)
										 : "memory");
			asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(Layout::barrier(base, 2 * cache, stage))
									 : "memory");
		}
		fetch(step + Layout::kPageDepth);
		asm volatile("cp.async.commit_group;" ::: "memory");
	}
	asm volatile("cp.async.wait_all;" ::: "memory");
}
__device__ void transpose(const Plan& plan, int head, uint32_t base) {
	int lane = threadIdx.x % 32, group = lane / 8, row = lane % 8;
	uint32_t even = lane < 16 ? 0x6420 : 0x7531, odd = even ^ 0x1111;
	uint32_t load_pos = (row + 8 * (group % 2)) * kRowBytes + (((4 * head + group / 2) ^ row) << 4);
	int dim = 16 * (group / 2) + 2 * row + (group % 2 ? row < 4 : row >= 4);
	for (int step = 0; step < plan.steps; ++step) {
		int stage = step % kStages, vstage = step % kVtStages;
		wait(Layout::barrier(base, 2, stage), (step / kStages) & 1);
		wait(Layout::vt_barrier(base, head, vstage, 1), ((step / kVtStages) & 1) ^ 1);
		uint32_t vaddr = base + Layout::kV + stage * kStageBytes;
		uint32_t vt = base + Layout::kVt + (head * kVtStages + vstage) * kVtBytes;
#pragma unroll
		for (int i = 0; i < 16; ++i) {
			int key_block = i / 2, dim_half = i % 2;
			asm volatile(
					"{\n.reg .b32 r0, r1, r2, r3, a, b, c, d;"
					"\nldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {r0, r1, r2, r3}, [%0];"
					"\nprmt.b32 a, r0, r1, %2;\nprmt.b32 b, r0, r1, %3;"
					"\nprmt.b32 c, r2, r3, %2;\nprmt.b32 d, r2, r3, %3;"
					"\nstmatrix.sync.aligned.m8n8.x4.shared.b16 [%1], {a, b, c, d};\n}" ::"r"(
							vaddr + key_block * 2048 + (load_pos ^ 32 * dim_half)),
					"r"(vt + (32 * dim_half + dim) * kTile + ((key_block ^ (dim % 8)) << 4)),
					"r"(even),
					"r"(odd)
					: "memory");
		}
		fence_async();
		arrive(Layout::barrier(base, 3, stage));
		arrive(Layout::vt_barrier(base, head, vstage, 0));
	}
}
__device__ void consume(
		const Params& args,
		const Tiles& tiles,
		const Plan& plan,
		int head,
		int req,
		int splits,
		int64_t unit,
		uint32_t base) {
	int warp = threadIdx.x % 128 / 32, lane = threadIdx.x % 32, qhead = lane / 4, col = lane % 4;
	int left[2], right[2];
	for (int h = 0; h < 2; ++h) {
		int row = 2 * warp + h;
		right[h] = tiles.last_query + row - (row >= plan.cut ? plan.skip : 0);
		left[h] = args.window < 0 ? 0 : right[h] - args.window;
	}
	const float scale = args.scale_log2;
	float row_max[2] = {-INFINITY, -INFINITY};
	float row_sum[2] = {0.f, 0.f};
	float accum[32];
#pragma unroll
	for (int i = 0; i < 32; ++i)
		accum[i] = 0.f;
	float* saved = static_cast<float*>(__cvta_shared_to_generic(base + Layout::kSaved)) + threadIdx.x - 128;
	int step = 0, end = plan.count;
next_leaf:
	for (; step < end; ++step) {
		int at = plan.local(step);
		if (step == plan.tail && end < plan.steps)
#pragma unroll
			for (int i = 0; i < 36; ++i)
				saved[256 * i] = i < 32 ? accum[i] : i < 34 ? row_max[i - 32] : row_sum[i - 34];
		int stage = step % kStages, vstage = step % kVtStages;
		uint32_t kaddr = base + stage * kStageBytes + 64 * head, qaddr = base + Layout::kQ + 64 * head;
		uint32_t vt = base + Layout::kVt + (head * kVtStages + vstage) * kVtBytes;
		uint64_t qlo = descriptor(qaddr), qhi = descriptor(qaddr + 32), klo = descriptor(kaddr),
						 khi = descriptor(kaddr + 32);
		uint64_t vdesc[4];
#pragma unroll
		for (int slice = 0; slice < 4; ++slice)
			vdesc[slice] = descriptor(vt + 32 * slice);
		wait(Layout::barrier(base, 0, stage), (step / kStages) & 1);
		fence_async();
		float scores[64];
		cute::warpgroup_arrive();
		wgmma(scores, qlo, klo, 0);
		wgmma(scores, qhi, khi, 1);
		wgmma_wait(scores);
		if (lane == 0) arrive(Layout::barrier(base, 1, stage));
		int tile_key = tiles.key(at);
		if (tile_key + kTile - 1 > tiles.last_query ||
				(args.window >= 0 && tile_key < tiles.last_query + kTokens - 1 - args.window)) {
#pragma unroll
			for (int i = 0; i < 64; ++i) {
				int key = tile_key + 8 * (i / 4) + 2 * col + i % 2, h = i / 2 % 2;
				if (key > right[h] || (args.window >= 0 && key < left[h])) scores[i] = -INFINITY;
			}
		}
		float alpha[2];
		float max_scaled[2];
#pragma unroll
		for (int half = 0; half < 2; ++half) {
			float maxima[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
#pragma unroll
			for (int i = 0; i < 16; ++i)
				maxima[i % 4] = fmaxf(maxima[i % 4], fmaxf(scores[4 * i + 2 * half], scores[4 * i + 2 * half + 1]));
			float tile_max = fmaxf(fmaxf(maxima[0], maxima[1]), fmaxf(maxima[2], maxima[3]));
			tile_max = fmaxf(tile_max, __shfl_xor_sync(~0u, tile_max, 2));
			tile_max = fmaxf(tile_max, __shfl_xor_sync(~0u, tile_max, 1));
			float previous = row_max[half];
			row_max[half] = fmaxf(previous, tile_max);
			float current = row_max[half] == -INFINITY ? 0.f : row_max[half];
			alpha[half] = ex2(fmul(scale, fadd(previous, -current)));
			max_scaled[half] = row_max[half] == -INFINITY ? 0.f : ffma(row_max[half], scale, -8.f);
		}
#pragma unroll
		for (int i = 0; i < 64; ++i)
			scores[i] = ex2(ffma(scores[i], scale, -max_scaled[i / 2 % 2]));
#pragma unroll
		for (int half = 0; half < 2; ++half) {
			float sum = at == 0 ? scores[2 * half] : ffma(alpha[half], row_sum[half], scores[2 * half]);
			sum = fadd(sum, scores[2 * half + 1]);
#pragma unroll
			for (int j = 1; j < 16; ++j) {
				sum = fadd(sum, scores[4 * j + 2 * half]);
				sum = fadd(sum, scores[4 * j + 2 * half + 1]);
			}
			row_sum[half] = sum;
		}
		uint32_t prob[4][4];
#pragma unroll
		for (int slice = 0; slice < 4; ++slice)
#pragma unroll
			for (int r = 0; r < 4; ++r) {
				int i = 16 * slice + 8 * (r / 2) + 2 * (r % 2);
				prob[slice][r] = pack_e4m3(scores[i], scores[i + 1], scores[i + 4], scores[i + 5]);
			}
		if (at > 0) {
#pragma unroll
			for (int i = 0; i < 32; ++i)
				accum[i] = fmul(accum[i], alpha[i / 2 % 2]);
		}
		wait(Layout::vt_barrier(base, head, vstage, 0), (step / kVtStages) & 1);
		cute::warpgroup_arrive();
#pragma unroll
		for (int slice = 0; slice < 4; ++slice)
			wgmma(accum, prob[slice], vdesc[slice], 1);
		wgmma_wait(accum);
		if (lane == 0) arrive(Layout::vt_barrier(base, head, vstage, 1));
	}
	unsigned owned = plan.rows(step - 1);
	float inv[2], lse[2];
#pragma unroll
	for (int half = 0; half < 2; ++half) {
		float sum = fadd(row_sum[half], __shfl_xor_sync(~0u, row_sum[half], 2));
		sum = fadd(sum, __shfl_xor_sync(~0u, sum, 1));
		inv[half] = (sum == 0.f || sum != sum) ? 0.f : rcp(sum);
		float scaled = fmul(sum, 0.00390625f);
		float top = row_max[half] == -INFINITY ? 0.f : row_max[half];
		lse[half] = (scaled == 0.f || scaled != scaled)
										? -INFINITY
										: ffma(fmul(scale, 0.693147182464599609375f), top, fmul(lg2(scaled), 0.693147182464599609375f));
	}
#pragma unroll
	for (int i = 0; i < 32; ++i)
		accum[i] = fmul(accum[i], inv[i / 2 % 2]);
	if (splits == 1) {
#pragma unroll
		for (int half = 0; half < 2; ++half) {
			int token = 2 * warp + half;
			if (!(owned & (1u << token))) continue;
			__nv_bfloat16* dest =
					args.output + ((int64_t(req) * kTokens + token) * kQueryHeads + head * kGroup + qhead) * kHeadDim + 2 * col;
#pragma unroll
			for (int j = 0; j < 8; ++j)
				*reinterpret_cast<__nv_bfloat162*>(dest + 8 * j) =
						__floats2bfloat162_rn(accum[4 * j + 2 * half], accum[4 * j + 2 * half + 1]);
		}
	} else {
		float* output = args.partial + (unit * kRows + head * 64 + 16 * warp + qhead) * kHeadDim + 2 * col;
#pragma unroll
		for (int i = 0; i < 16; ++i)
			if (owned & (1u << (2 * warp + i % 2)))
				*reinterpret_cast<float2*>(output + 8 * (i / 2) + 8 * kHeadDim * (i % 2)) = {
						accum[4 * (i / 2) + 2 * (i % 2)], accum[4 * (i / 2) + 2 * (i % 2) + 1]};
		if (col == 0)
			for (int r = 0; r < 2; ++r)
				if (owned & (1u << (2 * warp + r))) args.lse[unit * kRows + head * 64 + 16 * warp + qhead + 8 * r] = lse[r];
	}
	if (step < plan.steps) {
#pragma unroll
		for (int i = 0; i < 36; ++i)
			(i < 32 ? accum[i] : i < 34 ? row_max[i - 32] : row_sum[i - 34]) = saved[256 * i];
		end += plan.count - plan.tail;
		goto next_leaf;
	}
	asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
__global__ void __launch_bounds__(kThreads, 1) verify_split_kernel(const __grid_constant__ Params args) {
	extern __shared__ uint8_t shared[];
	int req = blockIdx.y, role = threadIdx.x / 128, head = role - 1, tid = threadIdx.x % 128, split = blockIdx.x;
	bool sec = split >= args.splits;
	if (sec) {
		int len = args.lengths[req], pfx = len - kTokens;
		if (pfx < 0) return;
		int first = args.window < 0 ? 0 : max(0, pfx - args.window) / kTile;
		int total = (len + kTile - 1) / kTile - first, t0 = pfx / kTile - first;
		int tile = t0 + split - args.splits;
		if (tile >= total) return;
		split = ((tile + 1) * args.splits - 1) / total;
		if (tile != t0 && split == ((t0 + 1) * args.splits - 1) / total) return;
	}
	const Tiles tiles(args, req, split);
	int64_t unit = int64_t(req) * args.splits + split;
	int splits = request_splits(args, req), row = threadIdx.x % kTokens;
	int par = args.parents ? args.parents[req * kTokens + row] : row;
	unsigned fk = __ballot_sync(~0u, row != par) & 255;
	int cut = fk ? __ffs(fk) - 1 : kTokens;
	int skip = fk ? cut - __shfl_sync(~0u, par, cut % kTokens, kTokens) : 0;
	bool fork = fk && tiles.count && tiles.last_query >= 0 && tiles.end * kTile > tiles.last_query;
	int tail = max(0, max(tiles.last_query, 0) / kTile - tiles.begin);
	bool ser = gridDim.x == args.splits || tail > 0;
	if (sec && (!fork || ser)) return;
	Plan plan{tiles.count, tail, tiles.count + (fork && ser ? tiles.count - tail : 0), cut, skip, sec, fork};
	if (tiles.count == 0) {
		if (splits > 1 && threadIdx.x < kRows) args.lse[unit * kRows + threadIdx.x] = -INFINITY;
		if (!splits && !blockIdx.x)
			for (int i = threadIdx.x; i < kRows * kHeadDim / 2; i += blockDim.x)
				reinterpret_cast<uint32_t*>(args.output)[int64_t(req) * kRows * kHeadDim / 2 + i] = 0;
		return;
	}
	uint32_t base = (uint32_t(__cvta_generic_to_shared(shared)) + 1023) & ~1023u;
	if (threadIdx.x == 0) {
		for (int stage = 0; stage < 4 * kStages + 4 * kVtStages; ++stage)
			asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(Layout::barrier(base, 0, stage)),
									 "r"(stage < 4 * kStages ? (stage / kStages == 1 ? 8 : 64) : (stage % 2 ? 4 : 32))
									 : "memory");
	}
	if (threadIdx.x < 64) return load(args, tiles, plan, req, base);
	uint4 qvec[2];
	for (int i = 0; i < 2 * (role > 0); ++i)
		qvec[i] = *reinterpret_cast<const uint4*>(
				args.query + ((int64_t(req) * kTokens + tid / 16) * kQueryHeads + head * kGroup + tid / 2 % kGroup) * kHeadDim +
				16 * (2 * tid + i) % 64);
	__syncthreads();
	if (role == 0) return transpose(plan, threadIdx.x / 32 - 2, base);
	for (int i = 0; i < 2; ++i) {
		int row = tid / 2;
		int chunk = 4 * head + (2 * tid + i) % 4;
		asm volatile(
				"st.shared.v4.u32 [%0], {%1,%2,%3,%4};" ::"r"(base + Layout::kQ + row * kRowBytes + ((chunk ^ (row % 8)) << 4)),
				"r"(qvec[i].x),
				"r"(qvec[i].y),
				"r"(qvec[i].z),
				"r"(qvec[i].w)
				: "memory");
	}
	fence_async();
	asm volatile("bar.sync %0, 128;" ::"r"(role) : "memory");
	consume(args, tiles, plan, head, req, splits, unit, base);
}
template <int Lanes>
__global__ void __launch_bounds__(256) verify_combine_kernel(const __grid_constant__ Params args) {
	constexpr int Rows = 256 / Lanes, Dims = kHeadDim / Lanes, Depth = 32 / Dims;
	__shared__ float weights[Rows][kMaxSplits];
	int req = blockIdx.y, local = threadIdx.x / Lanes, part = threadIdx.x % Lanes, lane = threadIdx.x % 16,
			row = blockIdx.x * Rows + local;
	asm volatile("griddepcontrol.wait;" ::: "memory");
	if (request_splits(args, req) <= 1) return;
	int splits = args.splits, bound = splits <= 16    ? 16
																		: splits <= 32  ? 32
																		: splits <= 64  ? 64
																		: splits <= 128 ? 128
																										: 256;
	int64_t first = int64_t(req) * splits;
	float lse[kMaxSplits / 16], lse_max = -INFINITY;
#pragma unroll
	for (int j = 0; j < kMaxSplits / 16; ++j) {
		int split = lane + 16 * j;
		lse[j] = split < bound && split < splits ? __ldcg(args.lse + (first + split) * kRows + row) : -INFINITY;
		lse_max = fmaxf(lse_max, lse[j]);
	}
	for (int offset = 8; offset >= 1; offset /= 2)
		lse_max = fmaxf(lse_max, __shfl_xor_sync(~0u, lse_max, offset));
	float top = lse_max == -INFINITY ? 0.f : lse_max;
	float sum = 0.f;
#pragma unroll
	for (int j = 0; j < kMaxSplits / 16; ++j) {
		if (lane + 16 * j >= bound) break;
		lse[j] = ex2(fmul(fadd(lse[j], -top), 1.44269502162933349609375f));
		sum = fadd(sum, lse[j]);
	}
	for (int offset = 8; offset >= 1; offset /= 2)
		sum = fadd(sum, __shfl_xor_sync(~0u, sum, offset));
	float inv = (sum == 0.f || sum != sum) ? 0.f : rcp(sum);
	if (part < 16)
		for (int j = 0; j < kMaxSplits / 16; ++j)
			if (lane + 16 * j < bound) weights[local][lane + 16 * j] = fmul(lse[j], inv);
	__syncthreads();
	float out[Dims] = {};
	for (int group = 0; group < splits; group += Depth) {
		float w[Depth], p[Depth][Dims];
#pragma unroll
		for (int i = 0; i < Depth; ++i) {
			w[i] = group + i < splits ? weights[local][group + i] : 0.f;
			const float* source = args.partial + ((first + group + i) * kRows + row) * kHeadDim + Dims * part;
			if (w[i] > 0.f) {
				if constexpr (Dims == 4) {
					float4 v = __ldcg(reinterpret_cast<const float4*>(source));
					p[i][0] = v.x, p[i][1] = v.y, p[i][2] = v.z, p[i][3] = v.w;
				} else {
					p[i][0] = __ldcg(source);
				}
			}
		}
#pragma unroll
		for (int i = 0; i < Depth; ++i)
			if (w[i] > 0.f)
#pragma unroll
				for (int d = 0; d < Dims; ++d)
					out[d] = ffma(w[i], p[i][d], out[d]);
	}
	int64_t head = (int64_t(req) * kTokens + row / kGroup % kTokens) * kQueryHeads + row / 64 * kGroup + row % kGroup;
#pragma unroll
	for (int d = 0; d < Dims; ++d)
		args.output[head * kHeadDim + Dims * part + d] = __float2bfloat16_rn(out[d]);
}
inline int schedule_splits(int batch, int pages, int window, int num_sms) {
	int splits = std::max(1, num_sms / batch);
	if (window >= 0)
		splits = std::min({splits, std::max(1, (pages + kTile - 1) / kTile), (window + kTokens + 2 * kTile - 2) / kTile});
	return std::min(splits, int(kMaxSplits));
}
struct Run {
	static void
	run(TensorView query,
			TensorView keys,
			TensorView values,
			TensorView page_table,
			TensorView lengths,
			TensorView partial,
			TensorView lse,
			TensorView output,
			int64_t window,
			double softmax_scale,
			muse_host::OptionalTensor parents) {
		using namespace host;
		using namespace muse_host;
		SymbolicDevice device;
		SymbolicSize batches{"batch"}, tokens{"tokens"}, pages{"pages"}, page_stride{"page_stride"}, slots{"slots"},
				kv_stride{"kv_stride"}, units{"units"};
		check_tensor<fp8_e4m3_t>(query, device, {tokens, kQueryHeads, kHeadDim});
		check_tensor<bf16_t>(output, device, {tokens, kQueryHeads, kHeadDim});
		for (auto cache : {keys, values})
			check_tensor<fp8_e4m3_t>(cache, device, {slots, 2, kHeadDim}, {kv_stride, kHeadDim, 1});
		check_tensor<int32_t>(page_table, device, {batches, pages}, {page_stride, 1});
		check_tensor<int32_t>(lengths, device, {batches});
		check_tensor<float>(lse, device, {units, kRows});
		check_tensor<float>(partial, device, {units, kRows, kHeadDim});
		if (parents.has_value()) check_tensor<int32_t>(parents.value(), device, {batches, kTokens}, {kTokens, 1});
		int batch = int(batches.unwrap()), width = int(pages.unwrap()), num_sms = 0;
		RuntimeCheck(tokens.unwrap() == batch * kTokens && kv_stride.unwrap() % 16 == 0, "bad verify batch");
		if (batch == 0) return;
		RuntimeCheck(
				cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, device.unwrap().device_id) == cudaSuccess,
				"sm count");
		int left = window >= width - 1 ? -1 : int(window), splits = schedule_splits(batch, width, int(window), num_sms);
		RuntimeCheck(splits == 1 || int64_t(batch) * splits <= units.unwrap(), "workspace too small");
		const Params args{
				tensor_data<const uint8_t>(query),
				tensor_data<const uint8_t>(keys),
				tensor_data<const uint8_t>(values),
				tensor_data<const int32_t>(page_table),
				tensor_data<const int32_t>(lengths),
				parents.has_value() ? tensor_data<const int32_t>(parents.value()) : nullptr,
				tensor_data<float>(partial),
				tensor_data<float>(lse),
				tensor_data<__nv_bfloat16>(output),
				kv_stride.unwrap(),
				page_stride.unwrap(),
				width,
				splits,
				left,
				float(double(float(softmax_scale)) * 1.44269504088896340736)};
		static const bool configured =
				cudaFuncSetAttribute(verify_split_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, Layout::kBytes) ==
				cudaSuccess;
		RuntimeCheck(configured, "cannot reserve shared memory");
		// Spare SMs per request can cover the second leaf's two tail tiles.
		LaunchKernel(
				dim3(splits + (parents.has_value() && batch < 8 ? 2 : 0), batch), kThreads, device.unwrap(), Layout::kBytes)(
				verify_split_kernel, args);
		if (splits > 1)
			// Give long split reductions more lanes per row.
			if (splits > 32)
				LaunchKernel(dim3(kRows / 4, batch), 256, device.unwrap()).enable_pdl(true)(verify_combine_kernel<64>, args);
			else
				LaunchKernel(dim3(kRows / 16, batch), 256, device.unwrap()).enable_pdl(true)(verify_combine_kernel<16>, args);
	}
};
}  // namespace sglang::muse_verify_attn
