// SP prefill experts' input rows pulled from the ranks' symmetric shards beside the expert GEMM (Hopper).
#pragma once
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/mbarrier.cuh>
#include <sgl_kernel/distributed/ptx.cuh>
#include <tvm/ffi/container/tensor.h>
#include <cstdint>
namespace sglang::row_pull {
using namespace device::ptx;
constexpr int kRowBytes = 8192, kBlockRows = 64, kMaxRanks = 8, kW = 4;
constexpr uint64_t kWaitTimeoutNs = 10ull * 1000 * 1000 * 1000;
__device__ __forceinline__ void bulk_load(uint32_t smem, const void* src, uint64_t* bar) {
	asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" ::"r"(smem),
							 "l"(src), "r"(kRowBytes), "r"(to_shared(bar)) : "memory");
}
__device__ __forceinline__ void bulk_store(void* dst, uint32_t smem) {
	asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;\ncp.async.bulk.commit_group;\n" ::"l"(dst),
							 "r"(smem), "r"(kRowBytes) : "memory");
}
template <int N, bool kRead = false> __device__ __forceinline__ void bulk_wait() {
	if constexpr (kRead) asm volatile("cp.async.bulk.wait_group.read %0;\n" ::"n"(N) : "memory");
	else asm volatile("cp.async.bulk.wait_group %0;\n" ::"n"(N) : "memory");
}
__device__ __forceinline__ int ld_flag(const int32_t* p, bool gpu) {
	int v;
	if (gpu) asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
	else v = static_cast<int>(load_acquire_sys(reinterpret_cast<const uint32_t*>(p)));
	return v;
}
__device__ __forceinline__ uint64_t now_ns() {
	uint64_t t;
	asm volatile("mov.u64 %0, %%globaltimer;\n" : "=l"(t));
	return t;
}
__device__ __forceinline__ void wait_trap(const char* what, int index, int value, int want) {
	printf("Muse Spark chunk XP: wait timed out (%s %d: %d < %d, bound 10 s)\n", what, index, value, want);
	__trap();
}
__global__ void stage_kernel(const int4* src, int4* dst, int64_t n16, int32_t* epoch, int32_t* done_ctas,
														 const int64_t* flag_ptrs, int rank, int world) {
	for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n16;
			 i += static_cast<int64_t>(gridDim.x) * blockDim.x)
		dst[i] = src[i];
	__syncthreads();
	if (threadIdx.x != 0) return;
	__threadfence_system();
	if (atomicAdd(done_ctas, 1) != static_cast<int>(gridDim.x) - 1) return;
	*done_ctas = 0;
	const int e = *epoch + 1;
	*epoch = e;
	__threadfence_system();
	for (int q = 0; q < world; ++q)
		asm volatile("st.release.sys.global.b32 [%0], %1;\n" ::"l"(reinterpret_cast<int32_t*>(flag_ptrs[q]) + rank), "r"(e)
								 : "memory");
}
__global__ void list_extent(const int32_t* topk_ids, int numel, int num_experts, int32_t* ext) {
	extern __shared__ int32_t hist[];
	for (int e = threadIdx.x; e < num_experts; e += blockDim.x) hist[e] = 0;
	__syncthreads();
	for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < numel; i += gridDim.x * blockDim.x) {
		const int e = topk_ids[i];
		if (e >= 0 && e < num_experts) atomicAdd_block(hist + e, 1);
	}
	__syncthreads();
	for (int e = threadIdx.x; e < num_experts; e += blockDim.x)
		if (hist[e] != 0) atomicAdd(ext + e, hist[e]);
}
__device__ __forceinline__ int used_blocks(const int32_t* ext, int num_experts) {
	int nb = 0;
	for (int e = 0; e < num_experts; ++e) nb += (ext[e] + kBlockRows - 1) / kBlockRows;
	return nb;
}
__global__ void list_first(const int32_t* sid, int num_valid, int topk, const int32_t* ext, int num_experts,
													 int32_t* firstpos) {
	__shared__ int nused;
	if (threadIdx.x == 0) nused = used_blocks(ext, num_experts) * kBlockRows;
	__syncthreads();
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= nused) return;
	const int r = sid[i];
	if (r < 0 || r >= num_valid) return;
	int32_t* f = firstpos + r / topk;
	if (*f > i) atomicMin(f, i);
}
__global__ void list_count(const int32_t* sid, int num_valid, int topk, const int32_t* ext, int num_experts,
													 const int32_t* firstpos, uint64_t* firstmask, int32_t* cnt, int32_t* rows_done, int nblk) {
	__shared__ int nused;
	if (threadIdx.x == 0) nused = used_blocks(ext, num_experts);
	__syncthreads();
	const int b = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
	const int lane = threadIdx.x & 31;
	if (b >= nblk) return;
	uint64_t m = 0;
	for (int h = 0; h < 2; ++h) {
		const int i = b * kBlockRows + h * 32 + lane;
		bool first = false;
		if (b < nused) {
			const int r = sid[i];
			first = r >= 0 && r < num_valid && firstpos[r / topk] == i;
		}
		m |= static_cast<uint64_t>(__ballot_sync(0xffffffffu, first)) << (32 * h);
	}
	if (lane == 0) {
		firstmask[b] = m;
		cnt[b] = __popcll(m);
		rows_done[b] = 0;
	}
}
__global__ void __launch_bounds__(1024) list_scan(const int32_t* cnt, int nblk, int32_t* blk_start, int32_t* ready) {
	__shared__ int32_t part[1024];
	const int per = (nblk + 1023) / 1024;
	const int b0 = threadIdx.x * per, b1 = min(b0 + per, nblk);
	int sum = 0;
	for (int b = b0; b < b1; ++b) sum += cnt[b];
	part[threadIdx.x] = sum;
	__syncthreads();
	for (int off = 1; off < 1024; off <<= 1) {
		const int v = threadIdx.x >= off ? part[threadIdx.x - off] : 0;
		__syncthreads();
		part[threadIdx.x] += v;
		__syncthreads();
	}
	int run = part[threadIdx.x] - sum;
	for (int b = b0; b < b1; ++b) {
		blk_start[b] = run;
		run += cnt[b];
	}
	if (threadIdx.x == 1023) blk_start[nblk] = part[1023];
	if (threadIdx.x == 0) ready[0] = ready[1] = 0;
}
__global__ void wait_started_kernel(const int32_t* ready, int num_ctas) {
	const uint64_t start = now_ns();
	int v;
	while ((v = ld_flag(ready + 1, true)) < num_ctas) {
		if (now_ns() - start > kWaitTimeoutNs) wait_trap("resident pull CTAs", 0, v, num_ctas);
		__nanosleep(64);
	}
}
struct Lists {
	int64_t *src_ptr, *dst_ptr;
	uint64_t* firstmask;
	int32_t *cnt, *rows_done, *blk_start, *row_blk, *row_src;
	__host__ __device__ Lists(int64_t* w, int tokens, int nblk) {
		src_ptr = w;
		dst_ptr = w + tokens;
		firstmask = reinterpret_cast<uint64_t*>(w + 2 * tokens);
		cnt = reinterpret_cast<int32_t*>(w + 2 * tokens + nblk);
		rows_done = cnt + nblk;
		blk_start = cnt + 2 * nblk;
		row_blk = cnt + 3 * nblk + 1;
		row_src = row_blk + tokens;
	}
};
__global__ void list_scatter(const int32_t* sid, int topk, int shard_rows, const int64_t* peers, char* x,
														 int64_t x_ld_bytes, const Lists l, int nblk) {
	const int b = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
	const int lane = threadIdx.x & 31;
	if (b >= nblk) return;
	const uint64_t m = l.firstmask[b];
	for (int h = 0; h < 2; ++h) {
		const int j = h * 32 + lane;
		if ((m >> j) & 1) {
			const int t = sid[b * kBlockRows + j] / topk;
			const int pos = l.blk_start[b] + __popcll(m & ((1ull << j) - 1));
			l.src_ptr[pos] = peers[t / shard_rows] + static_cast<int64_t>(t % shard_rows) * kRowBytes;
			l.dst_ptr[pos] = reinterpret_cast<int64_t>(x) + static_cast<int64_t>(t) * x_ld_bytes;
			l.row_blk[pos] = b;
			l.row_src[pos] = t / shard_rows;
		}
	}
}
__device__ __forceinline__ void publish(const Lists& l, int nblk, int32_t* ready) {
	const int lane = threadIdx.x & 31;
	int cur = 0;
	uint64_t start = now_ns();
	while (cur < nblk) {
		const int b = cur + lane;
		int done = 0;
		if (b < nblk) asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];\n" : "=r"(done) : "l"(l.rows_done + b) : "memory");
		const bool full = b >= nblk || done >= l.cnt[b];
		const uint32_t m = __ballot_sync(0xffffffffu, !full);
		const int k = m == 0 ? min(32, nblk - cur) : __ffs(m) - 1;
		if (k > 0) {
			cur += k;
			start = now_ns();
			if (lane == 0)
				asm volatile("fence.acq_rel.gpu;\nst.release.gpu.global.b32 [%0], %1;\n" ::"l"(ready), "r"(cur) : "memory");
		} else {
			if (lane == 0 && now_ns() - start > kWaitTimeoutNs) wait_trap("copied rows of block", cur, l.rows_done[cur], l.cnt[cur]);
			__nanosleep(256);
		}
		__syncwarp();
	}
}
__global__ void __launch_bounds__(32 * (kW + 1), 1)
		pull_kernel(const Lists l, int nblk, const int32_t* epoch_p, const int32_t* flags, int32_t* ready) {
	constexpr int kStagesW = 24 / kW, kAheadW = kStagesW - 2 > 16 ? 16 : kStagesW - 2, kSlackW = 2, kChunk = 8;
	constexpr int kQueue = kSlackW + 4;
	extern __shared__ __align__(128) char smem[];
	const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
	if (threadIdx.x == 0) atomicAdd(ready + 1, 1);
	if (warp == kW) {
		if (blockIdx.x == 0) publish(l, nblk, ready);
		return;
	}
	const int nrows = l.blk_start[nblk];
	const int epoch = *epoch_p;
	const uint32_t ring = to_shared(smem) + warp * kStagesW * kRowBytes;
	uint64_t* bars = reinterpret_cast<uint64_t*>(smem + kW * kStagesW * kRowBytes) + warp * kStagesW;
	if (lane == 0) {
		for (int s = 0; s < kStagesW; ++s) mbar_init(bars + s, 1);
		asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
	}
	__syncwarp();
	const int P = gridDim.x * kW, prog = blockIdx.x * kW + warp;
	uint32_t nl = 0, ns = 0, ready_src = 0;
	char* slot_dst[kStagesW];
	int slot_blk[kStagesW];
	int queue[kQueue];
	int nq = 0;
	auto count_stored = [&](bool all) {
		const int keep = all ? 0 : kSlackW;
		if (nq <= keep) return;
		if (all) bulk_wait<0>(); else bulk_wait<kSlackW>();
		asm volatile("fence.proxy.async;\nfence.acq_rel.gpu;\n" ::: "memory");
		for (int q = 0; q < nq - keep; ++q)
			asm volatile("red.relaxed.gpu.global.add.s32 [%0], 1;\n" ::"l"(l.rows_done + queue[q]) : "memory");
		for (int q = nq - keep; q < nq; ++q) queue[q - (nq - keep)] = queue[q];
		nq = keep;
	};
	auto service = [&]() {
		const int s = ns % kStagesW;
		mbar_wait_parity(bars + s, (ns / kStagesW) & 1);
		bulk_store(slot_dst[s], ring + s * kRowBytes);
		++ns;
		queue[nq++] = slot_blk[s];
		if (nq == kQueue) count_stored(false);
	};
	auto drain = [&]() {
		while (ns < nl) service();
		count_stored(true);
	};
	constexpr int kPerBatch = 32 / kChunk;
	for (int c0 = prog * kChunk; c0 < nrows; c0 += P * kChunk * kPerBatch) {
		const int row = c0 + (lane / kChunk) * P * kChunk + (lane % kChunk);
		const bool live = row < nrows;
		const int64_t cs = live ? l.src_ptr[row] : 0, cd = live ? l.dst_ptr[row] : 0;
		const int cb = live ? l.row_blk[row] : 0;
		const uint32_t need = __reduce_or_sync(0xffffffffu, live ? 1u << l.row_src[row] : 0u) & ~ready_src;
		if (need != 0) {
			if (lane == 0) {
				bool ok = true;
				for (int s = 0; s < kMaxRanks; ++s)
					if (((need >> s) & 1) && ld_flag(flags + s, false) < epoch) ok = false;
				if (!ok) drain();
				for (int s = 0; s < kMaxRanks; ++s)
					if ((need >> s) & 1) {
						const uint64_t start = now_ns();
						int v;
						while ((v = ld_flag(flags + s, false)) < epoch) {
							if (now_ns() - start > kWaitTimeoutNs) wait_trap("source epoch", s, v, epoch);
							__nanosleep(128);
						}
					}
				asm volatile("fence.proxy.async;\n" ::: "memory");
			}
			ready_src |= need;
			__syncwarp();
		}
		const uint32_t lm = __ballot_sync(0xffffffffu, live);
		for (int j = 0; j < 32; ++j) {
			if (!((lm >> j) & 1)) continue;
			const char* sj = reinterpret_cast<const char*>(__shfl_sync(0xffffffffu, cs, j));
			char* dj = reinterpret_cast<char*>(__shfl_sync(0xffffffffu, cd, j));
			const int bj = __shfl_sync(0xffffffffu, cb, j);
			if (lane == 0) {
				if (nl - ns >= static_cast<uint32_t>(kAheadW)) service();
				if (nl >= static_cast<uint32_t>(kStagesW)) bulk_wait<kStagesW - kAheadW - 1, true>();
				const int s = nl % kStagesW;
				slot_dst[s] = dj;
				slot_blk[s] = bj;
				mbar_arrive_expect_tx(bars + s, kRowBytes);
				bulk_load(ring + s * kRowBytes, sj, bars + s);
				++nl;
			}
		}
		__syncwarp();
	}
	if (lane == 0) drain();
}
constexpr int kMaxPeers = 32;
__global__ void wait_kernel(const int32_t* cnt, const int32_t* slots, int n, int32_t want, uint64_t bound_ns, const int64_t* sig) {
	const int i = threadIdx.x;
	if (sig != nullptr && i < n) {
		__threadfence_system();
		asm volatile("st.release.sys.global.b32 [%0], %1;\n" ::"l"(sig[i]), "r"(want) : "memory");
	}
	if (i < n) {
		const int32_t* p = cnt + slots[i];
		int v = ld_flag(p, false);
		if (static_cast<int32_t>(v - want) < 0) {
			const uint64_t start = now_ns();
			for (;;) {
				__nanosleep(128);
				v = ld_flag(p, false);
				if (static_cast<int32_t>(v - want) >= 0) break;
				if (bound_ns != 0 && now_ns() - start > bound_ns) {
					printf("Muse Spark SP owner combine: wait timed out (peer slot %d: %d < %d, bound %llu ms)\n", slots[i], v, want,
								 static_cast<unsigned long long>(bound_ns / 1000000ull));
					__trap();
				}
			}
		}
	}
	__syncthreads();
	__threadfence_system();
}
}
namespace sglang {
struct MuseSparkRowPull {
	using TV = tvm::ffi::TensorView;
	template <typename T> static T* p(const TV& t) {
		return static_cast<T*>(t.data_ptr());
	}
	static int nblk(const TV& sorted_ids) {
		return static_cast<int>((sorted_ids.numel() + row_pull::kBlockRows - 1) / row_pull::kBlockRows);
	}
	static void stage(const TV shard, const TV symm, const TV epoch, const TV done_ctas, const TV flag_ptrs, int64_t rank,
										int64_t num_ctas) {
		using namespace host;
		RuntimeCheck(shard.size(1) * 2 == row_pull::kRowBytes && shard.size(0) <= symm.size(0) && flag_ptrs.numel() <= row_pull::kMaxRanks,
								 "row pull stage: rows of 8,192 B within the buffer, at most 8 ranks");
		LaunchKernel(dim3(static_cast<unsigned>(num_ctas)), dim3(512), shard.device())(
				row_pull::stage_kernel, p<const int4>(shard), p<int4>(symm), shard.size(0) * row_pull::kRowBytes / 16,
				p<int32_t>(epoch), p<int32_t>(done_ctas), p<const int64_t>(flag_ptrs), static_cast<int>(rank),
				static_cast<int>(flag_ptrs.numel()));
	}
	static void build_list(const TV sorted_ids, const TV topk_ids, int64_t num_experts, int64_t num_valid, int64_t topk,
												 int64_t shard_rows, const TV peers, const TV x, const TV firstpos, const TV ext, const TV work,
												 const TV ready) {
		using namespace host;
		using namespace row_pull;
		const int ns = static_cast<int>(sorted_ids.numel()), nb = nblk(sorted_ids), numel = static_cast<int>(topk_ids.numel());
		const int tokens = static_cast<int>(x.size(0)), ne = static_cast<int>(num_experts), tk = static_cast<int>(topk);
		const int nv = static_cast<int>(num_valid);
		RuntimeCheck(x.size(1) * 2 == kRowBytes && ext.numel() >= ne && numel == nv && firstpos.numel() >= tokens &&
										 work.numel() >= work_words(tokens, nb), "row pull lists: sizes");
		const auto dev = x.device();
		const int32_t* sid = p<const int32_t>(sorted_ids);
		int32_t *ex = p<int32_t>(ext), *fp = p<int32_t>(firstpos);
		const Lists l(p<int64_t>(work), tokens, nb);
		RuntimeCheck(cudaMemsetAsync(ex, 0, sizeof(int32_t) * ne, LaunchKernel::resolve_device(dev)) == cudaSuccess, "ext zero");
		LaunchKernel(dim3(std::min(132, (numel + 1023) / 1024)), dim3(256), dev, sizeof(int32_t) * ne)(
				list_extent, p<const int32_t>(topk_ids), numel, ne, ex);
		LaunchKernel(dim3((ns + 255) / 256), dim3(256), dev)(list_first, sid, nv, tk, ex, ne, fp);
		LaunchKernel(dim3((nb + 7) / 8), dim3(256), dev)(list_count, sid, nv, tk, ex, ne, fp, l.firstmask, l.cnt, l.rows_done, nb);
		LaunchKernel(dim3(1), dim3(1024), dev)(list_scan, l.cnt, nb, l.blk_start, p<int32_t>(ready));
		LaunchKernel(dim3((nb + 7) / 8), dim3(256), dev)(list_scatter, sid, tk, static_cast<int>(shard_rows), p<const int64_t>(peers),
																										 p<char>(x), x.stride(0) * 2, l, nb);
	}
	static void wait_started(const TV ready, int64_t num_ctas) {
		host::LaunchKernel(dim3(1), dim3(32), ready.device())(row_pull::wait_started_kernel, p<const int32_t>(ready),
																												 static_cast<int>(num_ctas));
	}
	static void pull(const TV sorted_ids, int64_t tokens, const TV work, const TV epoch, const TV flags, const TV ready,
									 int64_t num_ctas) {
		using namespace host;
		using namespace row_pull;
		const int nb = nblk(sorted_ids);
		RuntimeCheck(work.numel() >= work_words(static_cast<int>(tokens), nb), "row pull lists: sizes");
		constexpr int smem = kW * (24 / kW) * (kRowBytes + 8);
		RuntimeCheck(cudaFuncSetAttribute(pull_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess,
								 "row pull shared memory");
		LaunchKernel(dim3(static_cast<unsigned>(num_ctas)), dim3(32 * (kW + 1)), work.device(), smem)(
				pull_kernel, Lists(p<int64_t>(work), static_cast<int>(tokens), nb), nb, p<const int32_t>(epoch), p<const int32_t>(flags),
				p<int32_t>(ready));
	}
	static int64_t work_words(int tokens, int nb) {
		return 2 * int64_t{tokens} + nb + (3 * int64_t{nb} + 1 + 2 * int64_t{tokens} + 1) / 2 + 1;
	}
	static void wait(const TV cnt, const TV slots, int64_t want, int64_t bound_ms, int64_t sig_ptr) {
		using namespace host;
		using namespace row_pull;
		SymbolicDevice device;
		device.set_options<kDLCUDA>();
		SymbolicSize W{"world"}, N{"peers"};
		TensorMatcher({W}).with_dtype<int32_t>().with_device(device).verify(cnt);
		TensorMatcher({N}).with_dtype<int32_t>().with_device(device).verify(slots);
		RuntimeCheck(N.unwrap() >= 1 && N.unwrap() <= kMaxPeers, "1 to 32 peers");
		LaunchKernel(dim3(1), dim3(32), device.unwrap())(wait_kernel, p<const int32_t>(cnt), p<const int32_t>(slots),
				static_cast<int>(N.unwrap()), static_cast<int32_t>(want), static_cast<uint64_t>(bound_ms) * 1000000ull,
				reinterpret_cast<const int64_t*>(sig_ptr));
	}
};
}
