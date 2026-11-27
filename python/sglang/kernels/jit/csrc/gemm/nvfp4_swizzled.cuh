// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Patrick Steele <p@psteele.net>, <patrick@hyperprior.net>
// Licensed under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0).

// SM90 NVFP4 MoE engine for Marlin-format checkpoints: route + gather, a W13 grouped GEMM with SiLU(gate) * up in its
// epilogue, a W2 grouped GEMM and the weighted finalize, on weights repacked at load by nvfp4_swizzled.py. It stands in
// for the Marlin MoE kernels and the Triton post-expert finalize, with their BF16 operands and roundings and FP32 sums
// in another order. Other GPUs, backends and layouts outside supported_layout() keep the Marlin path. Ordering: the
// gather waits for the whole planner grid; W2 tiles wait for the W13 tile counters of the rows they read.

#pragma once
#include "nvfp4_common_sm90.cuh"
namespace sglang::nvfp4_swizzled {
using namespace nvfp4_common;

// One MoE call's plan on one rank: ids [R / q, q] global experts; home slot s = id - start < E; routes[s * R + i];
// rev[route]: its gathered row or -1; ends: see plan_tiles; buf: 256 append counters, then chunk_sizes.
struct Planner {
	const int* ids;
	int *routes, *counts, *ends, *rev, *buf, *chunk_sizes;
	long long* history;
	int R, E, local, nranks, start, tile;
	int* ready = nullptr;
	const int* real = nullptr;
	const int* seen = nullptr;
	int q = 1;
	int *cursor = nullptr, *waves = nullptr;
	int arrive = -1, per_source = 0, group = 1;
	bool striped = false;
};

constexpr int kRouteChunk = 4096, kScatterRoutesPerThread = 16, kWindows = 4;

__device__ __forceinline__ int route_id(const Planner& p, int r) {
	return p.real && r >= max(*p.real, 0) * p.q ? -1 : p.ids[r];
}

__global__ void count_routes_per_chunk(const Planner p) {
	wait_predecessor();
	launch_dependents();
	__shared__ int counts[256];
	for (int g = threadIdx.x; g < 256; g += blockDim.x)
		counts[g] = 0;
	__syncthreads();
	const int end = min(p.R, int(blockIdx.x + 1) * kRouteChunk), G = p.local * p.nranks;
	for (int r = blockIdx.x * kRouteChunk + threadIdx.x; r < end; r += blockDim.x) {
		const int g = route_id(p, r);
		if (g >= 0 && g < G) atomicAdd(counts + g, 1);
	}
	__syncthreads();
	for (int g = threadIdx.x; g < 256; g += blockDim.x)
		p.chunk_sizes[blockIdx.x * 256 + g] = counts[g];
}
// Counts and tile tables: ends[0..E] tile prefix by slot, ends[E + 1 + i] slots by descending count, ends[2E + 1 + i]
// their tile prefix. Adds real rows to the history windows that whole-expert placement reads.
SGL_DEVICE void plan_tables(const Planner& p) {
	__shared__ int s_gcounts[256], s_win[kWindows * 256], s_counts[256], s_tiles[256], s_ends[257];
	const int R = p.R, E = p.E, start = p.start, tile = p.tile, tid = threadIdx.x, G = p.nranks * p.local;
	if (tid < G) s_gcounts[tid] = 0;
	for (int i = tid; i < 256; i += blockDim.x)
		p.buf[i] = 0;
	if (R < 8192)
		for (int r = tid; r < R; r += blockDim.x)
			p.rev[r] = -1;
	__syncthreads();
	if (p.chunk_sizes) {
		if (tid < G) {
			int total = 0;
#pragma unroll 8
			for (int c = 0; c < (R + kRouteChunk - 1) / kRouteChunk; ++c)
				total += p.chunk_sizes[c * 256 + tid];
			s_gcounts[tid] = total;
		}
	} else
		for (int r = tid; r < R; r += blockDim.x) {
			int g = route_id(p, r);
			if (g >= 0 && g < G) atomicAdd(s_gcounts + g, 1);
		}
	__syncthreads();
	// History: real rows only (padding never places experts): rows [seen[2], seen[2] + seen[3])
	// into kWindows windows of seen[1] rows after the seen[0] already counted.
	const int done = p.history ? p.seen[0] : 0, width = p.history ? p.seen[1] : 0;
	if (width > 0 && done < kWindows * width) {
		const int first = p.seen[2] * p.q, real = min(min(max(*p.real, 0), R / p.q), p.seen[2] + p.seen[3]) * p.q;
		for (int i = tid; i < kWindows * G; i += blockDim.x)
			s_win[i] = 0;
		__syncthreads();
		for (int r = first + tid; r < real; r += blockDim.x) {
			const int g = p.ids[r], w = (done + (r - first) / p.q) / width;
			if (g >= 0 && g < G && w < kWindows) atomicAdd(s_win + w * G + g, 1);
		}
		__syncthreads();
		for (int i = tid; i < kWindows * G; i += blockDim.x)
			if (s_win[i])
				atomicAdd(reinterpret_cast<unsigned long long*>(p.history + i), static_cast<unsigned long long>(s_win[i]));
	}
	for (int s = tid; s < E; s += blockDim.x) {
		int count = s_gcounts[start + s];
		s_counts[s] = count;
		s_tiles[s] = (count + tile - 1) / tile;
	}
	__syncthreads();
	if (tid < 32) {
		int carry = 0;
		for (int base = 0; base < E; base += 32) {
			int s = base + tid, v = s < E ? s_tiles[s] : 0;
			for (int d = 1; d < 32; d <<= 1) {
				int u = __shfl_up_sync(0xffffffff, v, d);
				if (tid >= d) v += u;
			}
			if (s < E) s_ends[s + 1] = carry + v;
			carry += __shfl_sync(0xffffffff, v, 31);
		}
		if (tid == 0) s_ends[0] = 0;
	}
	__syncthreads();
	for (int s = tid; s < E; s += blockDim.x) {
		p.counts[s] = s_counts[s];
		p.ends[s] = s_ends[s];
		int count = s_counts[s], rank = 0, before = 0;
		for (int j = 0; j < E; ++j) {
			if (s_counts[j] > count || (s_counts[j] == count && j < s)) {
				++rank;
				before += s_tiles[j];
			}
		}
		p.ends[E + 1 + rank] = s;
		p.ends[2 * E + 2 + rank] = before + s_tiles[s];
	}
	if (tid == 0) {
		p.ends[E] = s_ends[E];
		p.ends[2 * E + 1] = 0;
	}
}

__global__ void plan_tiles(const Planner p) {
	wait_predecessor();
	launch_dependents();
	plan_tables(p);
}

// Unchunked plans only (R < 8192): block E also writes plan_tiles' tables (256 threads), so the planning is one grid
// hop before gather, not two. The lists then bound their scan by R, not by the counts block E is writing: same lists.
// Only with gather behind it: gather waits for this whole grid, so every later kernel sees complete tables.
__global__ void plan_routes(const Planner p) {
	wait_predecessor();
	launch_dependents();
	if (blockIdx.x == p.E) return plan_tables(p);
	__shared__ int sums[8];
	const int R = p.R, s = blockIdx.x, gid = p.start + s, count = gridDim.x > p.E ? R : p.counts[s];
	const int tid = threadIdx.x, lane = tid & 31, warp = tid / 32;
	int* list = p.routes + size_t(s) * R;
	for (int pass = 0, before = 0; pass < R && before < count; pass += 256 * kScatterRoutesPerThread) {
		const int first = pass + tid * kScatterRoutesPerThread;
		unsigned matches = 0;
#pragma unroll
		for (int i = 0; i < kScatterRoutesPerThread; ++i)
			if (first + i < R && route_id(p, first + i) == gid) matches |= 1u << i;
		const int n = __popc(matches);
		int warp_inclusive = n;
#pragma unroll
		for (int delta = 1; delta < 32; delta *= 2) {
			const int below = __shfl_up_sync(0xffffffff, warp_inclusive, delta);
			if (lane >= delta) warp_inclusive += below;
		}
		if (lane == 31) sums[warp] = warp_inclusive;
		__syncthreads();
		int ordinal = before + warp_inclusive - n, pass_total = 0;
#pragma unroll
		for (int w = 0; w < 8; ++w) {
			if (w < warp) ordinal += sums[w];
			pass_total += sums[w];
		}
		for (; matches; matches &= matches - 1)
			list[ordinal++] = first + __ffs(matches) - 1;
		before += pass_total;
		__syncthreads();
	}
}

__global__ void plan_routes_chunked(const Planner p) {
	wait_predecessor();
	launch_dependents();
	int r = blockIdx.x * 256 + threadIdx.x, lane = threadIdx.x & 31, e = -1;
	if (r < p.R) {
		p.rev[r] = -1;
		int g = route_id(p, r);
		if (g >= p.start && g < p.start + p.local) e = g - p.start;
	}
	unsigned peers = __match_any_sync(0xffffffff, e);
	if (e >= 0) {
		int leader = __ffs(peers) - 1, base = 0;
		if (lane == leader)
			base = atomicAdd(p.cursor ? p.cursor + r / kRouteChunk * 256 + p.start + e : p.buf + e, __popc(peers));
		base = __shfl_sync(peers, base, leader) + __popc(peers & ((1u << lane) - 1));
		p.routes[size_t(e) * p.R + base] = r;
	}
}
// Arrival waves: rank d = arrive gets source (d - a) % n's rows a-th; a tile runs in the wave of its last route's
// arrival. cursor[c * 256 + g]: expert g's routes before chunk c in wave order; waves[w * (2E + 1) + i]: wave w's
// tile prefix (i <= E), [E + 1 + s]: slot s's first tile in wave w.
constexpr int kWaves = 8;

SGL_DEVICE int arrival_of(const Planner& p, int c) {
	int last = min(p.nranks - 1, (min(p.R, (c + 1) * kRouteChunk) - 1) / p.q / p.per_source), a = 0;
	for (int s = min(p.nranks - 1, c * kRouteChunk / p.q / p.per_source); s <= last; ++s)
		a = max(a, (p.arrive - s + p.nranks) % p.nranks);
	return a;
}

__global__ void plan_arrival(const Planner p) {
	wait_predecessor();
	launch_dependents();
	__shared__ int s_cnt[kWaves][32], s_base[kWaves + 1][32], s_before[kWaves + 1][32];
	const int E = p.E, tid = threadIdx.x, w = tid / 32, s = tid % 32, T = p.tile;
	const int chunks = (p.R + kRouteChunk - 1) / kRouteChunk;
	int count = 0;
	if (s < E && w < kWaves)
		for (int c = 0; c < chunks; ++c)
			if (arrival_of(p, c) / p.group == w) count += p.chunk_sizes[c * 256 + p.start + s];
	if (w < kWaves) s_cnt[w][s] = count;
	__syncthreads();
	if (tid < 32) {
		int sum = 0;
		for (int a = 0; a < kWaves; ++a) {
			s_base[a][s] = sum;
			sum += s_cnt[a][s];
		}
		s_base[kWaves][s] = sum;
		if (s < E) {
			int run[kWaves] = {}, g = p.start + s;
			for (int j = 0; j < chunks; ++j) {
				int c = j;
				if (p.striped) {
					int per = p.per_source * p.q / (4 * kRouteChunk);
					c = (j / per % p.nranks * 4 + j / (per * p.nranks)) * per + j % per;
				}
				int a = arrival_of(p, c) / p.group;
				p.cursor[c * 256 + g] = s_base[a][s] + run[a];
				run[a] += p.chunk_sizes[c * 256 + g];
			}
		}
	}
	__syncthreads();
	{
		int C = s < E ? p.counts[s] : 0, all = (C + T - 1) / T, cum = s_base[w][s];
		s_before[w][s] = w == kWaves || C <= cum ? all : cum / T;
	}
	__syncthreads();
	if (w == kWaves) return;
	int* out = p.waves + w * (2 * E + 1);
	int slot = s < E ? p.ends[E + 1 + s] : 0, v = s < E ? s_before[w + 1][slot] - s_before[w][slot] : 0;
	for (int d = 1; d < 32; d <<= 1) {
		int u = __shfl_up_sync(0xffffffff, v, d);
		if (s >= d) v += u;
	}
	if (s < E) {
		out[s + 1] = v;
		out[E + 1 + s] = p.ends[s] + s_before[w][s];
	}
	if (s == 0) out[0] = 0;
}

constexpr int kStripes = 4;

// A whole M tile belongs to the earliest output stripe that consumes any of its rows.
// Store lists per expert while retaining the parent's order among tiles in the same list.
__global__ void stripe_lists(
		const int* routes,
		const int* counts,
		const int* ends,
		int* bands,
		int stride,
		int slots,
		int route_count,
		int routes_per_stripe,
		int tile) {
	wait_predecessor();
	launch_dependents();
	int e = blockIdx.x, lane = threadIdx.x % 32, warp = threadIdx.x / 32;
	__shared__ int labels[8];
	int n = counts[e], taken[kStripes] = {};
	for (int base = 0; base * tile < n; base += 8) {
		int mt = base + warp, label = kStripes;
		for (int j = lane; j < tile && mt * tile + j < n; j += 32) {
			int route = routes[size_t(e) * route_count + mt * tile + j];
			label = min(label, route / routes_per_stripe % kStripes);
		}
		for (int d = 16; d; d /= 2)
			label = min(label, __shfl_down_sync(~0u, label, d));
		if (lane == 0) labels[warp] = label;
		__syncthreads();
		if (threadIdx.x < kStripes) {
			int k = threadIdx.x;
			for (int i = 0; i < 8; ++i) {
				if (labels[i] == k) bands[k * stride + 2 * slots + 1 + ends[e] + taken[k]++] = ends[e] + base + i;
			}
		}
		__syncthreads();
	}
	if (threadIdx.x < kStripes) bands[threadIdx.x * stride + e + 1] = taken[threadIdx.x];
}

__global__ void stripe_prefix(const int* ends, int* bands, int stride, int slots) {
	wait_predecessor();
	launch_dependents();
	int* b = bands + blockIdx.x * stride;
	int lane = threadIdx.x, expert = lane < slots ? ends[slots + 1 + lane] : 0;
	int count = lane < slots ? b[expert + 1] : 0;
	for (int d = 1; d < 32; d *= 2) {
		int x = __shfl_up_sync(~0u, count, d);
		if (lane >= d) count += x;
	}
	if (!lane) b[0] = 0;
	if (lane < slots) {
		b[lane + 1] = count;
		b[slots + 1 + expert] = ends[expert];
	}
}

struct Params {
	const unsigned* code;
	const unsigned short* scale;
	const float* global;
	const int* ends;
	const int* counts;
	bf16* out;
	int E, K, N, global_stride;
	int* ready = nullptr;
	const int* waves = nullptr;
};

SGL_DEVICE void wait_ready(const int* flag, int target) {
	for (int v;; __nanosleep(32)) {
		asm volatile("ld.acquire.gpu.global.b32 %0,[%1];" : "=r"(v) : "l"(flag) : "memory");
		if (v >= target) break;
	}
	asm volatile("fence.proxy.async.global;" ::: "memory");
}

SGL_DEVICE int expert_for_tile(const int* ends, int E, int mt) {
	int lo = 0, hi = E;
	while (lo + 1 < hi) {
		int mid = (lo + hi) / 2;
		if (mt >= ends[mid])
			lo = mid;
		else
			hi = mid;
	}
	return lo;
}

template <int N>
struct Layout {
	static constexpr int GROUPS = N == 64 ? 4 : N == 160 ? 3 : 2, CHAINS = N == 128 ? 2 : 1;
	static constexpr int STAGES = N <= 32 ? 4 : 3, KT = N == 64 || N == 8 ? 4 : 2, THREADS = 128 * (GROUPS + 1);
	static constexpr int CB = KT * 2048, SB = KT * 256;
	static constexpr int AB = N * 128, CODE = KT * AB, SCALE = CODE + GROUPS * CB;
	static constexpr int STEP = SCALE + GROUPS * SB;
	static constexpr int EP_ROWS = N <= 32 ? 8 : 16, EPILOGUE = STAGES * STEP;
	static constexpr int BYTES = EPILOGUE + GROUPS * 4 * EP_ROWS * 24 * 2;
	static_assert(BYTES + 1024 <= 232448, "Configuration exceeds SM90 shared memory");
};

struct TileInfo {
	int mt, nt, valid;
	float restore;
	bf16 gs;
};

struct Maps {
	CUtensorMap box[3];
};
// SiLU(gate) * up as the silu_and_mul kernel computes it (fast math: subnormals flush to zero).
SGL_DEVICE bf16 silu_and_mul(bf16 gate, bf16 up) {
	float gate_value = __bfloat162float(gate), up_value = __bfloat162float(up), result;
	asm("{.reg .f32 t;"
			"mul.ftz.f32 t,%1,0fBFB8AA3B;"
			"ex2.approx.ftz.f32 t,t;"
			"add.ftz.f32 t,t,0f3F800000;"
			"rcp.approx.ftz.f32 t,t;"
			"mul.ftz.f32 t,%1,t;"
			"mul.ftz.f32 %0,%2,t;}"
			: "=f"(result)
			: "f"(gate_value), "f"(up_value));
	return __float2bfloat16_rn(result);
}

// Grouped GEMM, largest experts first (Waved: one wave's tiles): weights decoded to Marlin's BF16 operands (E2M1 x
// block scale), FP32 accumulation, Marlin's rounding (round_scaled).

template <int N, bool Gate, bool Waved = false>
__global__ __launch_bounds__(Layout<N>::THREADS, N == 8 ? 2 : (N == 32 ? 3 : 1)) void gemm(
		const __grid_constant__ Maps map, const __grid_constant__ Params p) {
	using L = Layout<N>;
	static_assert(N != 32 || L::STEP == 17408);
	constexpr int GROUPS = L::GROUPS, STAGES = L::STAGES, CHAINS = L::CHAINS, WIDTH = 64 * GROUPS;
	constexpr int kGroupM = 4;
	extern __shared__ __align__(1024) unsigned char sm[];
	__shared__ unsigned long long full[STAGES], empty[STAGES];
	__shared__ TileInfo infos[STAGES + 1];
	int tid = threadIdx.x, worker = tid / 128, lt = tid % 128;
	if (tid < STAGES) {
		initialize_barrier(shared_address(full + tid));
		initialize_barrier(shared_address(empty + tid), 128 * GROUPS);
	}
	asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
	__syncthreads();
	const int *schedule = p.ends + p.E + 1, *scheduled_ends = schedule + p.E;
	const int* order = Waved ? p.waves : scheduled_ends;
	const int ntiles = (p.N + WIDTH - 1) / WIDTH, ntotal = order[p.E] * ntiles;
	const int steps = p.K / (L::KT * 64), prefetched = min(STAGES, steps);
	auto jobs = [&](auto role) {
		constexpr int ROLE = decltype(role)::value;
		constexpr bool PRODUCER = ROLE == 1, PREFETCH = ROLE == 2;
		int seq = 0, count = 0;
		if constexpr (PRODUCER) {
			if (Gate || N > 32) wait_predecessor();
			launch_dependents();
		}
		for (int job = blockIdx.x; job < ntotal; job += gridDim.x, ++count) {
			int e = 0, mt = 0, nt = 0;
			auto decode_job = [&]() {
				int scheduled = expert_for_tile(order, p.E, job / ntiles);
				e = schedule[scheduled];
				int local = job - order[scheduled] * ntiles;
				int base = Waved ? p.waves[p.E + 1 + e] : p.ends[e];
				int first_m = base + local / (kGroupM * ntiles) * kGroupM;
				int gm = min(kGroupM, (Waved ? base + order[scheduled + 1] - order[scheduled] : p.ends[e + 1]) - first_m);
				int rem = local % (kGroupM * ntiles);
				mt = first_m + rem % gm;
				if constexpr (Waved && !Gate) mt = p.waves[2 * p.E + 1 + mt];
				nt = rem / gm;
			};
			if constexpr (PRODUCER || PREFETCH) decode_job();
			auto describe = [&]() {
				bf16 gs = __float2bfloat16(p.global[e * p.global_stride]);
				return TileInfo{
						mt,
						nt,
						min(N, p.counts[e] - (mt - p.ends[e]) * N),
						restore_exponent(p.scale, e, p.N, p.K),
						__hmul(gs, __float2bfloat16(0x1p119f))};
			};
			TileInfo& info = infos[count % (STAGES + 1)];
			int box = 0;
			auto pick = [&](int valid) { box = N == 32 && valid <= 16 ? 1 + (valid > 8) : 0; };
			auto load = [&](int ki, int serial, int parts = 3) {
				int st = serial % STAGES;
				uint32_t barrier = shared_address(full + st);
				unsigned char* stage = sm + st * L::STEP;
				if (parts & 1) {
					expect_bytes(barrier, L::STEP - (box ? L::KT * (N - 8 * box) * 128 : 0));
#pragma unroll
					for (int g = 0; g < GROUPS; ++g) {
						int col = min(nt * GROUPS + g, p.N / 64 - 1);
						size_t base = (size_t(e) * (p.N / 64) + col) * (p.K / 64) + ki * L::KT;
						copy_bulk(stage + L::CODE + g * L::CB, p.code + base * 512, L::CB, barrier);
						copy_bulk(stage + L::SCALE + g * L::SB, p.scale + base * 128, L::SB, barrier);
					}
				}
				if (parts & 2) {
#pragma unroll
					for (int sub = 0; sub < L::KT; ++sub) {
						int column = (ki * L::KT + sub) * 64;
						copy_rows(shared_address(stage + sub * L::AB), &map.box[box], column, mt * N, barrier);
					}
				}
			};
			if constexpr (PREFETCH) {
				info = describe();
				pick(info.valid);
				for (int i = 0; i < prefetched; ++i)
					load(i, i, 1);
				return;
			}
			if constexpr (PRODUCER) {
				TileInfo next = describe();
				pick(next.valid);
				if (!Gate && N <= 32) wait_ready(p.ready + mt, p.K / 32);
				for (int ki = 0; ki < steps; ++ki, ++seq) {
					int st = seq % STAGES;
					if (seq >= STAGES) wait_barrier(shared_address(empty + st), (seq / STAGES - 1) & 1);
					if (ki == 0 && count > 0) info = next;
					if (lt == 0) load(ki, seq, seq < prefetched ? 2 : 3);
				}
			} else {
				auto compute = [&](auto width) {
					constexpr int ACTIVE = decltype(width)::value;
					float acc[ACTIVE / 2] = {}, odd[CHAINS == 2 ? ACTIVE / 2 : 1] = {};
					Mma<ACTIVE, N == 8 ? -1 : (N == 32 ? 0 : CHAINS)>::template run<L, STAGES>(
							acc, odd, shared_address(sm), shared_address(full), shared_address(empty), seq, steps, worker, lt);
					seq += steps;
					unsigned ep_tid;
					asm volatile("mov.u32 %0,%%tid.x;" : "=r"(ep_tid));
					int worker = ep_tid / 128, lt = ep_tid % 128, lane = lt % 32, warp = lt / 32;
					TileInfo meta = info;
					mt = meta.mt;
					nt = meta.nt;
					int valid = meta.valid;
					if constexpr (CHAINS == 2) {
#pragma unroll
						for (int j = 0; j < ACTIVE / 2; ++j)
							acc[j] += odd[j];
					}
					bf16 gs = meta.gs;
					float restore = meta.restore;
					int buffer = (worker * 4 + warp) * L::EP_ROWS * 24;
					bf16* smem = reinterpret_cast<bf16*>(sm + L::EPILOGUE) + buffer;
					if (nt * WIDTH + worker * 64 >= p.N) return;

#pragma unroll
					for (int row0 = 0; row0 < ACTIVE; row0 += L::EP_ROWS) {
#pragma unroll
						for (int rr = 0; rr < L::EP_ROWS && rr < ACTIVE; rr += 8) {
#pragma unroll
							for (int q = 0; q < 2; ++q) {
								int r = rr + 2 * (lane % 4) + q, j = (row0 + rr) / 8 * 4 + q;
								int off = r * 24 + lane / 4;
								bool live = row0 + r < valid;
								if constexpr (Gate) {
									auto pair = __floats2bfloat162_rn(acc[j] * restore, acc[j + 2] * restore);
									pair = __hmul2(pair, __bfloat162bfloat162(gs));
									bf16 value = silu_and_mul(pair.x, pair.y);
									smem[off] = live ? value : bf16(0.0f);
								} else {
									smem[off] = live ? round_scaled(acc[j], gs, restore) : bf16(0.0f);
									smem[off + 8] = live ? round_scaled(acc[j + 2], gs, restore) : bf16(0.0f);
								}
							}
						}
						__syncwarp();
						constexpr int VECTORS = Gate ? 1 : 2;
						if (lane < min(ACTIVE, L::EP_ROWS) * VECTORS) {
							int r = row0 + lane / VECTORS, c = (lane % VECTORS) * 8;
							size_t off = size_t(mt * N + r) * (Gate ? p.N / 2 : p.N) +
													 (nt * WIDTH + worker * 64 + warp * 16) / (Gate ? 2 : 1) + c;
							*reinterpret_cast<uint4*>(p.out + off) =
									*reinterpret_cast<const uint4*>(smem + (lane / VECTORS) * 24 + c);
						}
						__syncwarp();
					}
					if constexpr (Gate && N <= 32) {
						asm volatile("bar.sync %0,128;" ::"r"(1 + worker) : "memory");
						if (lt == 0) {
							__threadfence();
							atomicAdd(p.ready + mt, 1);
						}
					}
				};
				if constexpr (N == 8) {
					compute(Constant<8>{});
				} else if constexpr (N < 128) {
					decode_job();
					const int live = min(N, __ldcg(p.counts + e) - (mt - p.ends[e]) * N);
					if (live <= 8)
						compute(Constant<8>{});
					else if (live <= 16)
						compute(Constant<16>{});
					else if (N == 64 && live <= 32)
						compute(Constant<32>{});
					else
						compute(Constant<N>{});
				} else if constexpr (N == 160) {
					wait_barrier(shared_address(full + seq % STAGES), seq / STAGES & 1);
					const int live = info.valid;
					if (live <= 64)
						compute(Constant<64>{});
					else if (live <= 96)
						compute(Constant<96>{});
					else if (live <= 128)
						compute(Constant<128>{});
					else
						compute(Constant<N>{});
				} else {
					compute(Constant<N>{});
				}
			}
		}
		if constexpr (PRODUCER && !Gate && N <= 32) wait_predecessor();
	};
	if (tid >= 128 * GROUPS) {
		asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(N <= 32 ? 24 : 32));
		if (tid == 128 * GROUPS) jobs(Constant<1>{});
		return;
	}
	asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(GROUPS == 4 ? 112 : GROUPS == 3 ? 160 : N <= 32 ? 72 : 232));
	if (tid == 32) jobs(Constant<2>{});
	if (Gate || N > 32) wait_predecessor();
	launch_dependents();
	jobs(Constant<0>{});
	if (!Gate && N <= 32) wait_predecessor();
}
constexpr int kGatherBatch = 8;
// Gathered rows hold K in the weight bank's order (_pack): inside each 64-K block, operand pair 4c + t is K pair
// 8t + c, so the four code words of lane t share the scale of 16-K block t. W13's rows are packed so that its output
// columns already come out in W2's K order.

__global__ void gather(const Planner p, const bf16* x, bf16* gx, int H, int Q, int rows, int wave) {
	const int *routes = p.routes, *counts = p.counts, *ends = p.ends;
	const int E = p.E, R = p.R, tile = p.tile;
	int* rev_map = p.rev;
	wait_predecessor();
	launch_dependents();
	int lane = threadIdx.x % 32, limit = min(rows, ends[E] * tile), vectors = H / 8;
	for (int i = blockIdx.x * blockDim.x + threadIdx.x; wave <= 0 && i < rows / tile; i += gridDim.x * blockDim.x)
		p.ready[i] = 0;
	const int* wv = wave >= 0 ? p.waves + wave * (2 * E + 1) : nullptr;
	if (wv) limit = wv[E] * tile;
	for (int at = blockIdx.x * 4 + threadIdx.x / 32; at < limit; at += gridDim.x * 4) {
		int e = wv ? ends[E + 1 + expert_for_tile(wv, E, at / tile)] : expert_for_tile(ends, E, at / tile);
		int row = wv ? (wv[E + 1 + e] + at / tile - wv[expert_for_tile(wv, E, at / tile)]) * tile + at % tile : at;
		int offset = row - ends[e] * tile;
		if (offset >= counts[e]) continue;
		int route = routes[size_t(e) * R + offset];
		if (lane == 0) rev_map[route] = row;
		auto pairs = reinterpret_cast<const unsigned*>(x + size_t(route / Q) * H);
		auto dst = reinterpret_cast<uint4*>(gx + size_t(row) * H);
		for (int first = lane; first < vectors; first += 32 * kGatherBatch) {
			unsigned chunk[kGatherBatch][4];
#pragma unroll
			for (int i = 0; i < kGatherBatch; ++i) {
				int v = first + 32 * i;
#pragma unroll
				for (int t = 0; t < 4; ++t)
					chunk[i][t] = v < vectors ? __ldcg(pairs + v / 8 * 32 + 8 * t + v % 8) : 0u;
			}
#pragma unroll
			for (int i = 0; i < kGatherBatch; ++i)
				if (first + 32 * i < vectors)
					dst[first + 32 * i] = make_uint4(chunk[i][0], chunk[i][1], chunk[i][2], chunk[i][3]);
		}
	}
}
union BfVector {
	uint4 bits;
	bf16 values[8];
};

// out[t] = sum in slot order of score * RMSNorm(y[rev_map[route]] * norm) (rev -1: not here). The compiled
// Triton finalizer op for op: same elements per thread, squares as fma(even, even, odd^2), its reduction tree,
// fused mean + eps, rsqrt.approx.ftz, score * value fused into the sum, one BF16 rounding.
template <int CAP, bool Striped = false>
__global__ __launch_bounds__(256) void finalize(
		const bf16* y,
		const float* scores,
		const int* rev_map,
		const bf16* norm,
		bf16* out,
		int Q,
		int H,
		float eps,
		int tokens,
		int panel = 0,
		int panel_rows = 0) {
	wait_predecessor();
	launch_dependents();
	constexpr int V = CAP / 2048;
	__shared__ float sums[2][8];
	int tid = threadIdx.x, lane = tid % 32, warp = tid / 32, bank = 0;
	float weight[V][8];
#pragma unroll
	for (int v = 0; v < V; ++v)
#pragma unroll
		for (int j = 0; j < 8; ++j) {
			int h = (v * 256 + tid) * 8 + j;
			weight[v][j] = norm ? (h < H ? float(norm[h]) : 0.0f) : 1.0f;
		}
	for (int t = blockIdx.x; t < tokens; t += gridDim.x) {
		int token = Striped ? (t / panel_rows * kStripes + panel) * panel_rows + t % panel_rows : t;
		float acc[V][8] = {};
		for (int base = 0; base < Q; base += 32) {
			int q = base + lane, r = -1;
			float route_score = 0.0f;
			if (q < Q) {
				r = rev_map[token * Q + q];
				if (r >= 0) route_score = scores[token * Q + q];
			}
			for (int slot = 0; slot < min(32, Q - base); ++slot) {
				int row = __shfl_sync(0xffffffff, r, slot);
				float score = __shfl_sync(0xffffffff, route_score, slot);
				if (row < 0) continue;
				float z[V][8], part[4 * V];
#pragma unroll
				for (int v = 0; v < V; ++v) {
					int h = (v * 256 + tid) * 8;
					BfVector values;
					auto source = reinterpret_cast<const uint4*>(y + size_t(row) * H + h);
					values.bits = h < H ? __ldcg(source) : uint4{};
#pragma unroll
					for (int j = 0; j < 8; ++j)
						z[v][j] = __fmul_rn(__bfloat162float(values.values[j]), weight[v][j]);
#pragma unroll
					for (int j = 0; j < 8; j += 2)
						part[v * 4 + j / 2] = __fmaf_rn(z[v][j], z[v][j], __fmul_rn(z[v][j + 1], z[v][j + 1]));
				}
#pragma unroll
				for (int n = 2 * V; n > 0; n /= 2)
#pragma unroll
					for (int i = 0; i < n; ++i)
						part[i] = __fadd_rn(part[2 * i], part[2 * i + 1]);
				float sum = part[0];
#pragma unroll
				for (int d = 16; d > 0; d /= 2)
					sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffff, sum, d));
				if (lane == 0) sums[bank][warp] = sum;
				__syncthreads();
				sum = lane < 8 ? sums[bank][lane] : 0.0f;
#pragma unroll
				for (int d = 4; d > 0; d /= 2)
					sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffff, sum, d));
				float inv, mean = __fmaf_rn(__shfl_sync(0xffffffff, sum, 0), 1.0f / H, eps);
				asm("rsqrt.approx.ftz.f32 %0,%1;" : "=f"(inv) : "f"(mean));
#pragma unroll
				for (int v = 0; v < V; ++v)
#pragma unroll
					for (int j = 0; j < 8; ++j)
						acc[v][j] = __fmaf_rn(__fmul_rn(z[v][j], inv), score, acc[v][j]);
				bank ^= 1;
			}
		}
#pragma unroll
		for (int v = 0; v < V; ++v) {
			int h = (v * 256 + tid) * 8;
			BfVector result;
#pragma unroll
			for (int j = 0; j < 8; ++j)
				result.values[j] = __float2bfloat16_rn(acc[v][j]);
			if (h < H) *reinterpret_cast<uint4*>(out + size_t(t) * H + h) = result.bits;
		}
	}
}
struct Engine {
	static void route(
			TensorView ids,
			TensorView routes,
			TensorView counts,
			TensorView ends,
			TensorView rev_map,
			TensorView plan_buf,
			TensorView x,
			TensorView gx,
			int64_t start,
			int64_t local,
			int64_t nranks,
			int64_t tile,
			TensorView history,
			TensorView real,
			TensorView seen,
			TensorView ready,
			int64_t arrive,
			int64_t per_source,
			int64_t group) {
		int E = counts.numel(), R = ids.numel();
		RuntimeCheck(local * nranks <= 256 && E == local, "Unsupported expert layout");
		bool track = history.numel(), chunked = R >= 8192;
		RuntimeCheck(!track || host::is_type<int64_t>(history.dtype()), "Route history must be int64");
		RuntimeCheck(!track || history.numel() >= kWindows * local * nranks, "Route history is too short");
		RuntimeCheck(!track || (host::is_type<int32_t>(real.dtype()) && real.numel() == 1), "Real rows: one int32");
		RuntimeCheck(!track || (host::is_type<int32_t>(seen.dtype()) && seen.numel() == 4), "Seen rows: four int32");
		int* buf = data(plan_buf);
		Planner p{
				data(ids),
				data(routes),
				data(counts),
				data(ends),
				data(rev_map),
				buf,
				chunked ? buf + 256 : nullptr,
				track ? static_cast<long long*>(history.data_ptr()) : nullptr,
				R,
				E,
				int(local),
				int(nranks),
				int(start),
				int(tile),
				data(ready),
				track ? static_cast<const int*>(data(real)) : nullptr,
				track ? static_cast<const int*>(data(seen)) : nullptr,
				int(ids.size(1))};
		auto device = ids.device();
		int chunks = (R + kRouteChunk - 1) / kRouteChunk;
		if (arrive >= 0) {
			RuntimeCheck(chunked && E <= 32 && nranks <= kWaves && per_source > 0, "Unsupported arrival plan");
			p.cursor = buf + 256 + 256 * chunks;
			p.waves = p.cursor + 256 * chunks;
			p.arrive = int(arrive);
			p.per_source = int(per_source);
			p.striped = group < 0;
			p.group = int(group < 0 ? -group : group);
		}
		int rows = gx.size(0), blocks = std::min((rows + 3) / 4, 16 * sm_count(device));
		if (chunked) PdlLaunch(chunks, 256, device)(count_routes_per_chunk, p);
		if (chunked || !blocks) {  // without gather behind it, a later kernel could start before block E's tables
			PdlLaunch(1, 1024, device)(plan_tiles, p);
			if (arrive >= 0) PdlLaunch(1, 288, device)(plan_arrival, p);
		}
		if (chunked)
			PdlLaunch((R + 255) / 256, 256, device)(plan_routes_chunked, p);
		else
			PdlLaunch(E + (blocks ? 1 : 0), 256, device)(plan_routes, p);  // block E (if any): plan_tiles
		if (blocks && arrive < 0) {
			int H = x.size(1), Q = ids.size(1);
			PdlLaunch(blocks, 128, device)(gather, p, data(x), data(gx), H, Q, rows, -1);
		}
	}

	static void feed(
			TensorView ids,
			TensorView routes,
			TensorView counts,
			TensorView ends,
			TensorView rev_map,
			TensorView plan_buf,
			TensorView x,
			TensorView gx,
			int64_t tile,
			int64_t wave,
			TensorView ready) {
		int E = counts.numel(), R = ids.numel(), chunks = (R + kRouteChunk - 1) / kRouteChunk;
		RuntimeCheck(wave >= 0 && wave < kWaves && E <= 32, "Unsupported wave");
		Planner p{};
		p.routes = data(routes);
		p.counts = data(counts);
		p.ends = data(ends);
		p.rev = data(rev_map);
		p.R = R;
		p.E = E;
		p.tile = int(tile);
		p.ready = data(ready);
		p.waves = static_cast<int*>(data(plan_buf)) + 256 + 512 * chunks;
		int rows = gx.size(0), blocks = std::min((rows + 3) / 4, 16 * sm_count(ids.device()));
		if (blocks)
			PdlLaunch(blocks, 128, ids.device())(
					gather, p, data(x), data(gx), int(x.size(1)), int(ids.size(1)), rows, int(wave));
	}

	template <bool Striped>
	static void finish(
			TensorView y,
			TensorView scores,
			TensorView rev_map,
			TensorView norm,
			TensorView out,
			double eps,
			int panel,
			int panel_rows) {
		int H = out.size(1), tokens = out.size(0);
		int capacity = H <= 2048 ? 2048 : H <= 4096 ? 4096 : H <= 8192 ? 8192 : 2 * 8192;
		RuntimeCheck(H <= capacity, "Unsupported finalize width");
		int blocks = std::min(tokens, 12 * sm_count(out.device()));
		if (!blocks) return;
		dispatch_value<2048, 4096, 8192, 2 * 8192>(capacity, [&](auto width) {
			PdlLaunch(blocks, 256, out.device())(
					nvfp4_swizzled::finalize<width, Striped>,
					data(y),
					data(scores),
					data(rev_map),
					data(norm),
					data(out),
					int(scores.size(1)),
					H,
					float(eps),
					tokens,
					panel,
					panel_rows);
		});
	}
	static void
	finalize(TensorView y, TensorView scores, TensorView rev_map, TensorView norm, TensorView out, double eps) {
		finish<false>(y, scores, rev_map, norm, out, eps, 0, 0);
	}

	static void stripe_fin(
			TensorView y,
			TensorView scores,
			TensorView rev,
			TensorView norm,
			TensorView out,
			double eps,
			int64_t panel,
			int64_t panel_rows) {
		RuntimeCheck(
				panel >= 0 && panel < kStripes && panel_rows > 0 && out.size(0) % panel_rows == 0 &&
						scores.size(0) == out.size(0) * kStripes,
				"Invalid expert return panel");
		finish<true>(y, scores, rev, norm, out, eps, int(panel), int(panel_rows));
	}

	static void stripe_plan(
			TensorView routes,
			TensorView counts,
			TensorView ends,
			TensorView bands,
			int64_t routes_per_stripe,
			int64_t tile) {
		int slots = counts.numel(), stride = bands.size(1);
		RuntimeCheck(
				slots > 0 && slots <= 32 && bands.size(0) == kStripes && tile > 0 && routes_per_stripe > 0,
				"Invalid return tile plan");
		auto device = counts.device();
		PdlLaunch(slots, 256, device)(
				stripe_lists,
				data(routes),
				data(counts),
				data(ends),
				data(bands),
				stride,
				slots,
				int(routes.size(1)),
				int(routes_per_stripe),
				int(tile));
		PdlLaunch(kStripes, 32, device)(stripe_prefix, data(ends), data(bands), stride, slots);
	}

	static void project(
			TensorView x,
			TensorView code,
			TensorView scale,
			TensorView global,
			TensorView ends,
			TensorView counts,
			TensorView out,
			int64_t tile,
			bool gate,
			TensorView ready,
			TensorView waves) {
		launch_project(x, code, scale, global, ends, counts, out, tile, gate, ready, waves, 0);
	}
	static void stripe_project(
			TensorView x,
			TensorView code,
			TensorView scale,
			TensorView global,
			TensorView ends,
			TensorView counts,
			TensorView out,
			int64_t tile,
			bool gate,
			TensorView ready,
			TensorView waves,
			int64_t reserve) {
		launch_project(x, code, scale, global, ends, counts, out, tile, gate, ready, waves, int(reserve));
	}
	static void launch_project(
			TensorView x,
			TensorView code,
			TensorView scale,
			TensorView global,
			TensorView ends,
			TensorView counts,
			TensorView out,
			int64_t tile,
			bool gate,
			TensorView ready,
			TensorView waves,
			int reserve) {
		int E = counts.numel(), K = x.size(1), rows = x.size(0);
		int N = gate ? out.size(1) * 2 : out.size(1);
		Maps map{make_tensor_map(x.data_ptr(), rows, K, tile, true)};
		for (int box = 1; tile == 32 && box < 3; ++box)
			map.box[box] = make_tensor_map(x.data_ptr(), rows, K, 8 * box, true);
		Params p{data(code), data(scale), data(global), data(ends), data(counts), data(out), E, K, N};
		p.global_stride = int(global.numel() / E);
		p.ready = data(ready);
		bool waved = waves.numel();
		RuntimeCheck(!waved || (gate ? tile >= 128 : tile == 160), "Unsupported wave tile");
		if (waved) p.waves = data(waves);
		auto device = x.device();
		int sms = sm_count(device);
		dispatch_value<8, 32, 64, 128, 160>(tile, [&](auto width) {
			using L = Layout<width>;
			constexpr int granule = 64 * L::KT * (width <= 32 ? L::STAGES : 1);
			RuntimeCheck(K % granule == 0, "K must fill whole pipeline stages");
			auto kernel = gate ? gemm<width, true> : gemm<width, false>;
			if constexpr (width >= 128)
				if (waved && gate) kernel = gemm<width, true, true>;
			if constexpr (width == 160)
				if (waved && !gate) kernel = gemm<width, false, true>;
			int resident = occupancy(kernel, L::THREADS, L::BYTES);
			int tiles = (N + 64 * L::GROUPS - 1) / (64 * L::GROUPS) * int(out.size(0) / width);
			int blocks = std::min((sms - std::clamp(reserve, 0, sms - 1)) * resident, tiles);

			if (width == 160 && blocks == sms * resident) blocks -= 1 - blocks % 2;
			if (blocks) PdlLaunch(blocks, L::THREADS, device, L::BYTES)(kernel, map, p);
		});
	}
};
}  // namespace sglang::nvfp4_swizzled
