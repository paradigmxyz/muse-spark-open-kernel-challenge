#pragma once
#include <sgl_kernel/utils.cuh>
#include <tvm/ffi/container/tensor.h>
#include <algorithm>
#include "../moe/w4a16_sm90_helpers.cuh"
namespace sglang::row_pull {
constexpr int kRowBytes = 8192;
constexpr int kBlockRows = 64;
constexpr int kMaxRanks = 8;
constexpr int kW = 2;
using w4a16_sm90::smem_u32;
SGL_DEVICE void mbar_wait(uint32_t bar, uint32_t parity) {
	while (!w4a16_sm90::mbar_try_wait(bar, parity)) {}
}
template <int N>
SGL_DEVICE void bulk_wait() {
	asm volatile("cp.async.bulk.wait_group %0;\n" ::"n"(N) : "memory");
}
SGL_DEVICE int ld_acquire_sys(const int32_t* p) {
	int v;
	asm volatile("ld.acquire.sys.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
	return v;
}
SGL_DEVICE int ld_acquire_gpu(const int32_t* p) {
	int v;
	asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
	return v;
}
__global__ void stage_kernel(const int4* src, int4* dst, int64_t n16, int32_t* epoch, int32_t* done_ctas, const int64_t* flag_ptrs, int rank, int world) {
	for (int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x; i < n16; i += int64_t(gridDim.x) * blockDim.x) dst[i] = src[i];
	__syncthreads();
	if (threadIdx.x != 0) return;
	__threadfence_system();
	if (atomicAdd(done_ctas, 1) != int(gridDim.x) - 1) return;
	*done_ctas = 0;
	const int e = *epoch + 1;
	*epoch = e;
	__threadfence_system();
	for (int q = 0; q < world; ++q)
		asm volatile("st.release.sys.global.b32 [%0], %1;\n" ::"l"(reinterpret_cast<int32_t*>(flag_ptrs[q]) + rank), "r"(e) : "memory");
}
__global__ void ids_kernel(
  const int64_t* peers, int64_t off, const int32_t* flags, const int32_t* epoch, const int32_t* map, int32_t* ids, int32_t* lid, int per, int n) {
	if (threadIdx.x * per < n)
		while (ld_acquire_sys(flags + threadIdx.x) < *epoch) __nanosleep(64);
	__syncthreads();
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= n) return;
	const int v = ld_acquire_sys(reinterpret_cast<const int32_t*>(peers[i / per] + off) + i % per);
	ids[i] = v;
	lid[i] = v < 0 ? -1 : map[v];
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
SGL_DEVICE int used_blocks(const int32_t* ext, int num_experts) {
	int nb = 0;
	for (int e = 0; e < num_experts; ++e) nb += (ext[e] + kBlockRows - 1) / kBlockRows;
	return nb;
}
__global__ void list_first(const int32_t* sid, int num_valid, int topk, const int32_t* ext, int num_experts, int32_t* firstpos) {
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
__global__ void list_count(const int32_t* sid, int num_valid, int topk, const int32_t* ext, int num_experts, const int32_t* firstpos, uint64_t* firstmask,
  int32_t* cnt, int32_t* rows_done, int nblk) {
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
		m |= uint64_t(__ballot_sync(0xffffffffu, first)) << (32 * h);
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
	while (ld_acquire_gpu(ready + 1) < num_ctas) __nanosleep(64);
}
__global__ void list_scatter(const int32_t* sid, int topk, int shard_rows, const int64_t* peers, char* x, int64_t x_ld_bytes, const uint64_t* firstmask,
  const int32_t* blk_start, int64_t* src_ptr, int64_t* dst_ptr, int32_t* row_blk, int32_t* row_src, int nblk) {
	const int b = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
	const int lane = threadIdx.x & 31;
	if (b >= nblk) return;
	const uint64_t m = firstmask[b];
	for (int h = 0; h < 2; ++h) {
		const int j = h * 32 + lane;
		if ((m >> j) & 1) {
			const int t = sid[b * kBlockRows + j] / topk;
			const int pos = blk_start[b] + __popcll(m & ((1ull << j) - 1));
			src_ptr[pos] = peers[t / shard_rows] + int64_t(t % shard_rows) * kRowBytes;
			dst_ptr[pos] = reinterpret_cast<int64_t>(x) + int64_t(t) * x_ld_bytes;
			row_blk[pos] = b;
			row_src[pos] = t / shard_rows;
		}
	}
}
struct PullArgs {
	const int64_t *src_ptr, *dst_ptr;
	const int32_t *row_blk, *row_src, *cnt, *blk_start, *epoch, *flags;
	int32_t *rows_done, *ready;
	int nblk, part, res;
};
SGL_DEVICE int ld_relaxed_gpu(const int32_t* p) {
	int v;
	asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
	return v;
}
__global__ void __launch_bounds__(32 * (kW + 1), 1) pull_kernel(const PullArgs a) {
	constexpr int kStagesW = 24 / kW, kAheadW = kStagesW - 2, kSlackW = 2, kChunk = 8;
	constexpr int kQueue = kSlackW + 4;
	extern __shared__ __align__(128) char smem[];
	const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
	if (threadIdx.x == 0 && a.res) atomicAdd(a.ready + 1, 1);
	if (warp == kW) {
		if (blockIdx.x == 0 && a.res) {
			int cur = 0;
			while (cur < a.nblk) {
				const int b = cur + lane;
				const bool full = b >= a.nblk || ld_relaxed_gpu(a.rows_done + b) >= a.cnt[b];
				const uint32_t m = __ballot_sync(0xffffffffu, !full);
				const int k = m == 0 ? min(32, a.nblk - cur) : __ffs(m) - 1;
				if (k > 0) {
					cur += k;
					if (lane == 0) {
						asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
						asm volatile("st.release.gpu.global.b32 [%0], %1;\n" ::"l"(a.ready), "r"(cur) : "memory");
					}
				} else {
					__nanosleep(256);
				}
				__syncwarp();
			}
		}
		return;
	}
	const int total = a.blk_start[a.nblk], cut = min(total, a.part), nrows = a.res ? total : cut;
	const int epoch = *a.epoch;
	const uint32_t ring = smem_u32(smem) + warp * kStagesW * kRowBytes;
	const uint32_t bars = smem_u32(smem) + kW * kStagesW * kRowBytes + warp * kStagesW * 8;
	if (lane == 0) {
		for (int s = 0; s < kStagesW; ++s) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(bars + 8 * s));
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
		if (all)
			bulk_wait<0>();
		else
			bulk_wait<kSlackW>();
		asm volatile("fence.proxy.async;\n" ::: "memory");
		asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
		for (int q = 0; q < nq - keep; ++q) asm volatile("red.relaxed.gpu.global.add.s32 [%0], %1;\n" ::"l"(a.rows_done + queue[q]), "r"(1) : "memory");
		for (int q = nq - keep; q < nq; ++q) queue[q - (nq - keep)] = queue[q];
		nq = keep;
	};
	auto service = [&]() {
		const int s = ns % kStagesW;
		mbar_wait(bars + 8 * s, (ns / kStagesW) & 1);
		asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;\n" ::"l"(slot_dst[s]), "r"(ring + s * kRowBytes), "r"(kRowBytes) : "memory");
		asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
		++ns;
		queue[nq++] = slot_blk[s];
		if (nq == kQueue) count_stored(false);
	};
	auto drain = [&]() {
		while (ns < nl) service();
		count_stored(true);
	};
	constexpr int kPerBatch = 32 / kChunk;
	for (int c0 = (a.res ? cut : 0) + prog * kChunk; c0 < nrows; c0 += P * kChunk * kPerBatch) {
		const int row = c0 + (lane / kChunk) * P * kChunk + (lane % kChunk);
		const bool live = row < nrows;
		const int64_t cs = live ? a.src_ptr[row] : 0, cd = live ? a.dst_ptr[row] : 0;
		const int cb = live ? a.row_blk[row] : 0;
		const uint32_t need = __reduce_or_sync(0xffffffffu, live ? 1u << a.row_src[row] : 0u) & ~ready_src;
		if (need != 0) {
			if (lane == 0) {
				bool ok = true;
				for (int s = 0; s < kMaxRanks; ++s)
					if (((need >> s) & 1) && ld_acquire_sys(a.flags + s) < epoch) ok = false;
				if (!ok) drain();
				for (int s = 0; s < kMaxRanks; ++s)
					if ((need >> s) & 1)
						while (ld_acquire_sys(a.flags + s) < epoch) __nanosleep(128);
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
				if (nl - ns >= uint32_t(kAheadW)) service();
				if (nl >= uint32_t(kStagesW)) asm volatile("cp.async.bulk.wait_group.read %0;\n" ::"n"(kStagesW - kAheadW - 1) : "memory");
				const int s = nl % kStagesW;
				slot_dst[s] = dj;
				slot_blk[s] = bj;
				asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bars + 8 * s), "r"(kRowBytes) : "memory");
				asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" ::"r"(ring + s * kRowBytes), "l"(sj),
				  "r"(kRowBytes), "r"(bars + 8 * s)
				  : "memory");
				++nl;
			}
		}
		__syncwarp();
	}
	if (lane == 0) drain();
}
}  // namespace sglang::row_pull
namespace sglang {
struct MuseSparkRowPull {
	using TensorView = tvm::ffi::TensorView;
	template <typename T>
	static T* ptr(const TensorView t) {
		return static_cast<T*>(t.data_ptr());
	}
	static void stage(const TensorView shard, const TensorView symm, const TensorView epoch, const TensorView done_ctas, const TensorView flag_ptrs, int64_t rank,
	  int64_t num_ctas) {
		using namespace host;
		using namespace row_pull;
		RuntimeCheck(flag_ptrs.numel() <= kMaxRanks, "stage");
		LaunchKernel(dim3(num_ctas), dim3(512), shard.device())(stage_kernel, ptr<const int4>(shard), ptr<int4>(symm), shard.size(0) * kRowBytes / 16,
		  ptr<int32_t>(epoch), ptr<int32_t>(done_ctas), ptr<const int64_t>(flag_ptrs), rank, flag_ptrs.numel());
	}
	static void build_list(const TensorView sorted_ids, const TensorView topk_ids, int64_t num_experts, int64_t num_valid, int64_t topk, int64_t shard_rows,
	  const TensorView peers, const TensorView x, const TensorView firstpos, const TensorView ext, const TensorView work, const TensorView ready) {
		using namespace host;
		using namespace row_pull;
		const int nsorted = int(sorted_ids.numel()), nblk = (nsorted + kBlockRows - 1) / kBlockRows;
		const int numel = int(topk_ids.numel()), ne = int(num_experts);
		const Lists l = lists(work, int(x.size(0)), nblk);
		auto* fp = ptr<int32_t>(firstpos);
		const auto* sid = ptr<const int32_t>(sorted_ids);
		const auto dev = x.device();
		auto* ex = ptr<int32_t>(ext);
		RuntimeDeviceCheck(cudaMemsetAsync(ex, 0, sizeof(int32_t) * ne, LaunchKernel::resolve_device(dev)));
		LaunchKernel(dim3(std::min(132, (numel + 1023) / 1024)), dim3(256), dev, sizeof(int32_t) * ne)(list_extent, ptr<const int32_t>(topk_ids), numel, ne, ex);
		LaunchKernel(dim3((nsorted + 255) / 256), dim3(256), dev)(list_first, sid, num_valid, topk, ex, ne, fp);
		LaunchKernel(dim3((nblk + 7) / 8), dim3(256), dev)(list_count, sid, num_valid, topk, ex, ne, fp, l.firstmask, l.cnt, l.rows_done, nblk);
		LaunchKernel(dim3(1), dim3(1024), dev)(list_scan, l.cnt, nblk, l.blk_start, ptr<int32_t>(ready));
		LaunchKernel(dim3((nblk + 7) / 8), dim3(256), dev)(list_scatter, sid, topk, shard_rows, ptr<const int64_t>(peers), ptr<char>(x), x.stride(0) * 2,
		  l.firstmask, l.blk_start, l.src_ptr, l.dst_ptr, l.row_blk, l.row_src, nblk);
	}
	static void ids(
	  const TensorView peers, int64_t off, const TensorView flags, const TensorView epoch, const TensorView map, const TensorView ids, const TensorView lid) {
		const int n = int(ids.numel());
		host::LaunchKernel(dim3((n + 255) / 256), dim3(256), ids.device())(row_pull::ids_kernel, ptr<const int64_t>(peers), off, ptr<const int32_t>(flags),
		  ptr<const int32_t>(epoch), ptr<const int32_t>(map), ptr<int32_t>(ids), ptr<int32_t>(lid), n / int(peers.numel()), n);
	}
	static void wait_started(const TensorView ready, int64_t num_ctas) {
		host::LaunchKernel(dim3(1), dim3(32), ready.device())(row_pull::wait_started_kernel, ptr<const int32_t>(ready), num_ctas);
	}
	static void pull(const TensorView sorted_ids, int64_t tokens, const TensorView work, const TensorView epoch, const TensorView flags, const TensorView ready,
	  int64_t num_ctas, int64_t part, bool res) {
		using namespace host;
		using namespace row_pull;
		const int nblk = int((sorted_ids.numel() + kBlockRows - 1) / kBlockRows);
		const Lists l = lists(work, int(tokens), nblk);
		const PullArgs a{l.src_ptr, l.dst_ptr, l.row_blk, l.row_src, l.cnt, l.blk_start, ptr<const int32_t>(epoch), ptr<const int32_t>(flags), l.rows_done,
		  ptr<int32_t>(ready), nblk, int(part), res};
		constexpr int smem = kW * 12 * (kRowBytes + 8);
		RuntimeDeviceCheck(cudaFuncSetAttribute(pull_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
		LaunchKernel(dim3(num_ctas), dim3(32 * (kW + 1)), work.device(), smem)(pull_kernel, a);
	}

 private:
	struct Lists {
		int64_t *src_ptr, *dst_ptr;
		uint64_t* firstmask;
		int32_t *cnt, *rows_done, *blk_start, *row_blk, *row_src;
	};
	static Lists lists(const TensorView work, int tokens, int nblk) {
		auto* w = ptr<int64_t>(work);
		auto* i32 = reinterpret_cast<int32_t*>(w + 2 * tokens + nblk);
		return {w, w + tokens, reinterpret_cast<uint64_t*>(w + 2 * tokens), i32, i32 + nblk, i32 + 2 * nblk, i32 + 3 * nblk + 1, i32 + 3 * nblk + 1 + tokens};
	}
};
}  // namespace sglang
