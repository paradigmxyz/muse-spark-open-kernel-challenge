#pragma once
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.cuh>
#include <climits>
namespace sglang {
namespace device::ep_balance {
constexpr int kChunks = 64;
constexpr int kMaxRanks = 64;
constexpr int kMaxPieces = 64;
constexpr int kPlanThreads = 1024;
constexpr int64_t kWeightOne = 1024;
constexpr float kSpeedAlpha = 0.5f;
constexpr float kMaxWeightDev = 0.1f;
__global__ void timestamp_kernel(int64_t* slot) {
	asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(*slot));
}
struct Piece {
	int expert, lo, hi, helper, index;
};
__global__ void chunk_hist_kernel( const int32_t* __restrict__ topk_ids, int num_tokens, int top_k, int chunk_tokens, int n_global, int32_t* __restrict__ hist) {
	extern __shared__ int s_hist[];
	for (int i = threadIdx.x; i < n_global; i += blockDim.x) s_hist[i] = 0;
	__syncthreads();
	const int t0 = blockIdx.x * chunk_tokens;
	const int t1 = min(num_tokens, t0 + chunk_tokens);
	for (int i = t0 * top_k + threadIdx.x; i < t1 * top_k; i += blockDim.x) {
		const int g = topk_ids[i];
		if (g >= 0 && g < n_global) atomicAdd(&s_hist[g], 1);
	}
	__syncthreads();
	for (int i = threadIdx.x; i < n_global; i += blockDim.x) hist[blockIdx.x * n_global + i] = s_hist[i];
}
struct PlanParams {
	const int32_t* hist;
	int n_global, n_ranks, n_local, block_n, move_cost, max_borrowed, slots, max_copy, n_rep, rank;
	const uint64_t* rank_base;
	int64_t expert_bytes[4];
	const uint16_t* global_scales;
	int32_t* keep_hi;
	Piece* pieces;
	int32_t* num_pieces;
	uint64_t* borrowed_src;
	uint16_t* borrowed_scale;
	int32_t* borrowed_owner;
	const int32_t* rep_state;
	const int64_t* rep_tables;
	const uint16_t* rep_gs;
	const uint64_t* timing_base;
	int64_t* last_load;
	float* time_per_load;
	int layer;
	bool fine;
};
__device__ __forceinline__ int pad_to(int n, int b) {
	return (n + b - 1) / b * b;
}
__global__ void __launch_bounds__(kPlanThreads) plan_kernel(const PlanParams p) {
	__shared__ int s_count[1024];
	__shared__ int s_keep[1024];
	__shared__ int64_t s_load[kMaxRanks];
	__shared__ int64_t s_weight[kMaxRanks];
	__shared__ int s_borrowed[kMaxRanks];
	__shared__ int s_copies[kMaxRanks];
	__shared__ int8_t s_holder[1024];
	__shared__ Piece s_pieces[kMaxPieces];
	__shared__ int s_num_pieces;
	extern __shared__ uint16_t s_chunk_hist[];
	const int tid = threadIdx.x;
	const int ng = p.n_global;
	for (int i0 = tid; i0 < kChunks * ng / 4; i0 += 4 * blockDim.x) {
		int4 v[4];
#pragma unroll
		for (int u = 0; u < 4; ++u)
			if (i0 + u * blockDim.x < kChunks * ng / 4) v[u] = reinterpret_cast<const int4*>(p.hist)[i0 + u * blockDim.x];
#pragma unroll
		for (int u = 0; u < 4; ++u)
			if (i0 + u * blockDim.x < kChunks * ng / 4)
				reinterpret_cast<uint2*>(s_chunk_hist)[i0 + u * blockDim.x] = make_uint2( (v[u].x & 0xFFFF) | static_cast<uint32_t>(v[u].y) << 16, (v[u].z & 0xFFFF) | static_cast<uint32_t>(v[u].w) << 16);
	}
	for (int r = tid; r < p.n_ranks; r += blockDim.x) s_borrowed[r] = s_copies[r] = 0;
	if (tid == 0) {
		bool have_all = p.timing_base != nullptr;
		float mean = 0.0f;
		if (have_all) {
			const int prev = 1 - p.layer % 2;
			for (int r = 0; r < p.n_ranks; ++r) {
				const volatile int64_t* t = reinterpret_cast<const volatile int64_t*>(p.timing_base[r]) + 2 * prev;
				const int64_t t0 = t[0], t1 = t[1], load = p.last_load[prev * p.n_ranks + r];
				if (p.layer > 0 && t1 > t0 && load > 0) {
					const float ratio = static_cast<float>(t1 - t0) / static_cast<float>(load);
					const float old = p.time_per_load[r];
					p.time_per_load[r] = old > 0.0f ? old + kSpeedAlpha * (ratio - old) : ratio;
				}
				have_all = have_all && p.time_per_load[r] > 0.0f;
				mean += p.time_per_load[r];
			}
			mean /= static_cast<float>(p.n_ranks);
		}
		for (int r = 0; r < p.n_ranks; ++r) {
			const float w = have_all ? p.time_per_load[r] / mean : 1.0f;
			s_weight[r] = lrintf(fminf(fmaxf(w, 1.0f - kMaxWeightDev), 1.0f + kMaxWeightDev) * kWeightOne);
		}
	}
	__syncthreads();
	for (int g = tid; g < ng; g += blockDim.x) {
		int c = 0;
		for (int k = 0; k < kChunks; ++k) c += s_chunk_hist[k * ng + g];
		s_count[g] = c;
		s_keep[g] = kChunks;
		if (p.max_copy > 0) {
			const int h = p.rep_state[g], slot = p.rep_state[ng + g];
			s_holder[g] = h >= 0 && h < p.n_ranks && slot >= 0 && slot < p.n_rep ? h : -1;
		}
	}
	__syncthreads();
	for (int r = tid / 32; r < p.n_ranks; r += blockDim.x / 32) {
		int64_t load = 0;
		for (int j = tid % 32; j < p.n_local; j += 32) load += pad_to(s_count[r * p.n_local + j], p.block_n);
		for (int off = 16; off > 0; off /= 2) load += __shfl_xor_sync(0xffffffffu, load, off);
		if (tid % 32 == 0) s_load[r] = load * s_weight[r];
	}
	__syncthreads();
	if (tid < 32) {
		const int lane = tid;
		auto argmax = [](int64_t key, int idx) {
			for (int off = 16; off > 0; off /= 2) {
				const int64_t k = __shfl_xor_sync(0xffffffffu, key, off);
				const int i = __shfl_xor_sync(0xffffffffu, idx, off);
				if (k > key || (k == key && i < idx)) key = k, idx = i;
			}
			return idx;
		};
		int np = 0;
		auto move = [&](int rmax, int h, int g, int64_t target, int cost, int* used, int index0) {
			const int hi = s_keep[g];
			int lo = 0, moved = 0;
			for (int base = 0; base < hi; base += 32) {
				const int i = base + lane;
				const int c = i < hi ? s_chunk_hist[(hi - 1 - i) * ng + g] : 0;
				int sum = c;
				for (int off = 1; off < 32; off *= 2) {
					const int v = __shfl_up_sync(0xffffffffu, sum, off);
					if (lane >= off) sum += v;
				}
				const int before = moved + sum - c;
				const bool stop = i < hi && before > 0 && before + c > target && (before + c - target) >= (target - before);
				const unsigned stops = __ballot_sync(0xffffffffu, stop);
				if (stops) {
					const int first = __ffs(stops) - 1;
					moved = __shfl_sync(0xffffffffu, before, first);
					lo = hi - (base + first);
					break;
				}
				moved += __shfl_sync(0xffffffffu, sum, 31);
			}
			if (moved == 0) return false;
			const int64_t owner_drop = pad_to(s_count[g], p.block_n) - pad_to(s_count[g] - moved, p.block_n);
			const int64_t owner_after = s_load[rmax] - owner_drop * s_weight[rmax];
			const int64_t helper_after = s_load[h] + (pad_to(moved, p.block_n) + cost) * s_weight[h];
			if (max(owner_after, helper_after) >= s_load[rmax]) return false;
			__syncwarp();
			if (lane == 0) {
				s_load[rmax] = owner_after;
				s_load[h] = helper_after;
				s_count[g] -= moved;
				s_keep[g] = lo;
				s_pieces[np] = Piece{g, lo, hi, h, index0 + used[h]++};
			}
			__syncwarp();
			++np;
			return true;
		};
		while (p.max_copy > 0 && np < kMaxPieces) {
			int64_t kmax = INT64_MIN, kt = INT64_MIN;
			int imax = INT_MAX, it = INT_MAX;
			for (int r = lane; r < p.n_ranks; r += 32)
				if (s_load[r] > kmax) kmax = s_load[r], imax = r;
			const int rmax = argmax(kmax, imax);
			const bool whole = p.move_cost >= (1 << 30);
			for (int j = lane; j < p.n_local; j += 32) {
				const int g = rmax * p.n_local + j, h = s_holder[g];
				if (h < 0 || h == rmax || s_count[g] == 0 || s_copies[h] >= p.max_copy || s_load[rmax] - s_load[h] <= p.block_n / 2 * (p.fine ? kWeightOne : 2 * kWeightOne))
					continue;
				const int64_t c = pad_to(s_count[g], p.block_n);
				const int64_t t = whole ? -max(s_load[rmax] - c * s_weight[rmax], s_load[h] + c * s_weight[h]) : min(static_cast<int64_t>(s_count[g]), (s_load[rmax] - s_load[h]) / (s_weight[rmax] + s_weight[h]));
				if (t > kt || (t == kt && h * ng + g < it)) kt = t, it = h * ng + g;
			}
			const int best = argmax(kt, it), h = best / ng, g = best % ng;
			if (best == INT_MAX) break;
			if (lane == 0) s_holder[g] = -1;
			if (!move(rmax, h, g, whole ? s_count[g] : (s_load[rmax] - s_load[h]) / (s_weight[rmax] + s_weight[h]), 0, s_copies, p.max_borrowed)) break;
		}
		while (np < kMaxPieces) {
			int64_t kmax = INT64_MIN, kmin = INT64_MIN;
			int imax = INT_MAX, imin = INT_MAX;
			for (int r = lane; r < p.n_ranks; r += 32) {
				if (s_load[r] > kmax) kmax = s_load[r], imax = r;
				if (s_borrowed[r] < p.max_borrowed && -s_load[r] > kmin) kmin = -s_load[r], imin = r;
			}
			const int rmax = argmax(kmax, imax), rmin = argmax(kmin, imin);
			if (rmin == INT_MAX || rmin == rmax) break;
			const int64_t gap = s_load[rmax] - s_load[rmin];
			const int64_t w_owner = s_weight[rmax], w_helper = s_weight[rmin];
			if (gap <= (p.move_cost + p.block_n / 2) * (p.fine ? kWeightOne : 2 * kWeightOne)) break;
			int64_t kg = INT64_MIN;
			int ig = INT_MAX;
			for (int j = lane; j < p.n_local; j += 32)
				if (s_count[rmax * p.n_local + j] > kg) kg = s_count[rmax * p.n_local + j], ig = rmax * p.n_local + j;
			const int g = argmax(kg, ig);
			const int64_t target = (gap - p.move_cost * w_helper) / (w_owner + w_helper);
			if (!move(rmax, rmin, g, target, p.move_cost, s_borrowed, 0)) break;
		}
		if (lane == 0) {
			s_num_pieces = np;
			*p.num_pieces = np;
		}
	}
	__syncthreads();
	const int np = s_num_pieces;
	for (int g = tid; g < ng; g += blockDim.x) p.keep_hi[g] = s_keep[g];
	if (p.timing_base != nullptr)
		for (int r = tid; r < p.n_ranks; r += blockDim.x)
			p.last_load[p.layer % 2 * p.n_ranks + r] = s_load[r] / s_weight[r];
	for (int i = tid; i < np; i += blockDim.x) p.pieces[i] = s_pieces[i];
	for (int i = tid; i < 4 * p.slots; i += blockDim.x) p.borrowed_src[i] = 0;
	for (int i = tid; i < 2 * p.slots; i += blockDim.x) p.borrowed_scale[i] = 0;
	for (int i = tid; i < p.slots; i += blockDim.x) p.borrowed_owner[i] = p.rank;
	for (int i = tid; i < 4 * p.max_copy; i += blockDim.x) p.borrowed_src[(4 + i / p.max_copy) * p.slots + p.max_borrowed + i % p.max_copy] = 0;
	__syncthreads();
	for (int i = tid; i < np; i += blockDim.x) {
		const Piece pc = s_pieces[i];
		if (pc.helper != p.rank) continue;
		const int owner = pc.expert / p.n_local, j = pc.expert % p.n_local, copy = pc.index >= p.max_borrowed;
		const int slot = copy ? p.rep_state[ng + pc.expert] : 0;
		for (int w = 0; w < 4; ++w)
			p.borrowed_src[(4 * copy + w) * p.slots + pc.index] = copy ? p.rep_tables[8 + w] + slot * p.rep_tables[12 + w] : p.rank_base[w * p.n_ranks + owner] + j * p.expert_bytes[w];
		for (int w = 0; w < 2; ++w)
			p.borrowed_scale[w * p.slots + pc.index] = copy ? p.rep_gs[w * p.n_rep + slot] : p.global_scales[w * ng + pc.expert];
		p.borrowed_owner[pc.index] = owner;
	}
}
__global__ void remap_kernel( const int32_t* __restrict__ topk_ids, int num_routes, int top_k, int chunk_tokens, int n_global, int n_local, int rank, const int32_t* __restrict__ keep_hi, const Piece* __restrict__ pieces, const int32_t* __restrict__ num_pieces, int32_t* __restrict__ local_ids) {
	for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < num_routes; i += gridDim.x * blockDim.x) {
		const int g = topk_ids[i];
		int out = -1;
		if (g >= 0 && g < n_global) {
			const int c = (i / top_k) / chunk_tokens;
			if (c < keep_hi[g]) {
				if (g / n_local == rank) out = g % n_local;
			} else {
				const int np = *num_pieces;
				for (int k = 0; k < np; ++k) {
					const Piece pc = pieces[k];
					if (pc.expert == g && c >= pc.lo && c < pc.hi) {
						if (pc.helper == rank) out = n_local + pc.index;
						break;
					}
				}
			}
		}
		local_ids[i] = out;
	}
}
}
inline void ep_balance_plan( const tvm::ffi::TensorView topk_ids, int64_t rank, int64_t n_ranks, int64_t block_n, int64_t move_cost, const tvm::ffi::TensorView rank_base, int64_t w13_codes_bytes, int64_t w13_scales_bytes, int64_t w2_codes_bytes, int64_t w2_scales_bytes, const tvm::ffi::TensorView global_scales, const tvm::ffi::TensorView workspace, const tvm::ffi::TensorView local_ids,
		const tvm::ffi::TensorView borrowed_src, const tvm::ffi::TensorView borrowed_scale, const tvm::ffi::TensorView borrowed_owner, const tvm::ffi::TensorView timing_base, const tvm::ffi::TensorView last_load, const tvm::ffi::TensorView time_per_load, int64_t layer, bool fine,
		const tvm::ffi::TensorView rep_state, const tvm::ffi::TensorView rep_tables, const tvm::ffi::TensorView rep_gs, int64_t max_copy) {
	using namespace host;
	using namespace device::ep_balance;
	const int num_tokens = static_cast<int>(topk_ids.size(0));
	const int top_k = static_cast<int>(topk_ids.size(1));
	const int n_global = static_cast<int>(global_scales.size(1));
	const int slots = static_cast<int>(borrowed_src.size(1));
	RuntimeCheck(n_ranks > 1 && n_ranks <= kMaxRanks && n_global % n_ranks == 0 && n_global <= 1024, "ep_balance supports up to 1024 experts over up to 64 ranks");
	RuntimeCheck(is_type<bf16_t>(global_scales.dtype()) && is_type<bf16_t>(borrowed_scale.dtype()), "ep_balance: global scales are bf16");
	const int64_t ws_needed = static_cast<int64_t>(kChunks + 1) * n_global + 1 + kMaxPieces * 5;
	RuntimeCheck(workspace.numel() >= ws_needed && is_type<int32_t>(workspace.dtype()), "ep_balance: workspace too small");
	const bool feedback = timing_base.numel() > 0;
	const DLDevice device = topk_ids.device();
	const int chunk_tokens = div_ceil(num_tokens, kChunks);
	RuntimeCheck(chunk_tokens <= 0xFFFF, "ep_balance_plan: chunk counts are 16-bit");
	const int used_chunks = div_ceil(num_tokens, chunk_tokens);
	int32_t* hist = static_cast<int32_t*>(workspace.data_ptr());
	int32_t* keep_hi = hist + kChunks * n_global;
	int32_t* num_pieces = keep_hi + n_global;
	Piece* pieces = reinterpret_cast<Piece*>(num_pieces + 1);
	const cudaStream_t stream = LaunchKernel::resolve_device(device);
	if (used_chunks < kChunks)
		RuntimeDeviceCheck(cudaMemsetAsync(hist + used_chunks * n_global, 0, sizeof(int32_t) * (kChunks - used_chunks) * n_global, stream));
	LaunchKernel(dim3(used_chunks), dim3(512), device, n_global * sizeof(int))( chunk_hist_kernel, static_cast<const int32_t*>(topk_ids.data_ptr()), num_tokens, top_k, chunk_tokens, n_global, hist);
	const int n_local = n_global / static_cast<int>(n_ranks);
	PlanParams p{.hist = hist, .n_global = n_global, .n_ranks = static_cast<int>(n_ranks), .n_local = n_local, .block_n = static_cast<int>(block_n), .move_cost = static_cast<int>(move_cost), .max_borrowed = slots - static_cast<int>(max_copy), .slots = slots, .max_copy = static_cast<int>(max_copy), .n_rep = max_copy > 0 ? static_cast<int>(rep_gs.numel() / 2) - n_local : 0,
			.rank = static_cast<int>(rank), .rank_base = static_cast<const uint64_t*>(rank_base.data_ptr()), .expert_bytes = {w13_codes_bytes, w13_scales_bytes, w2_codes_bytes, w2_scales_bytes}, .global_scales = static_cast<const uint16_t*>(global_scales.data_ptr()), .keep_hi = keep_hi, .pieces = pieces, .num_pieces = num_pieces, .borrowed_src = static_cast<uint64_t*>(borrowed_src.data_ptr()),
			.borrowed_scale = static_cast<uint16_t*>(borrowed_scale.data_ptr()), .borrowed_owner = static_cast<int32_t*>(borrowed_owner.data_ptr()), .rep_state = static_cast<const int32_t*>(rep_state.data_ptr()), .rep_tables = static_cast<const int64_t*>(rep_tables.data_ptr()), .rep_gs = static_cast<const uint16_t*>(rep_gs.data_ptr()) + (max_copy > 0 ? 2 * n_local : 0),
			.timing_base = feedback ? static_cast<const uint64_t*>(timing_base.data_ptr()) : nullptr, .last_load = static_cast<int64_t*>(last_load.data_ptr()), .time_per_load = static_cast<float*>(time_per_load.data_ptr()), .layer = static_cast<int>(layer), .fine = fine};
	const int hist_smem = kChunks * n_global * static_cast<int>(sizeof(uint16_t));
	static const bool smem_opt_in = [] {
		RuntimeDeviceCheck(cudaFuncSetAttribute(plan_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kChunks * 1024 * 2));
		return true;
	}();
	(void)smem_opt_in;
	LaunchKernel(dim3(1), dim3(kPlanThreads), device, hist_smem)(plan_kernel, p);
	const int num_routes = num_tokens * top_k;
	LaunchKernel(dim3(std::min(1024, div_ceil(num_routes, 256))), dim3(256), device)( remap_kernel, static_cast<const int32_t*>(topk_ids.data_ptr()), num_routes, top_k, chunk_tokens, n_global, p.n_local, p.rank, keep_hi, pieces, num_pieces, static_cast<int32_t*>(local_ids.data_ptr()));
}
inline void ep_balance_timestamp(const tvm::ffi::TensorView slots, int64_t index) {
	using namespace host;
	LaunchKernel(dim3(1), dim3(1), slots.device())( device::ep_balance::timestamp_kernel, static_cast<int64_t*>(slots.data_ptr()) + index);
}
}
