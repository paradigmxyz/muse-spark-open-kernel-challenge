#include "all_gather_norm_residual.cuh"

namespace sglang {

using host::distributed::Optional, host::distributed::TensorView;

namespace muse_all_gather_rmsnorm {

using muse_ag_norm::kVec;

struct Params {
	uint8_t* ws_local;
	std::array<uint8_t*, device::distributed::kMaxWorldSize> ws;
	device::distributed::Counter* counter;
	uint32_t num_counters;
	uint32_t half_bytes;
	uint32_t rank;
	const bf16_t* local;
	const bf16_t* weight;
	bf16_t* out;
	const int32_t* slot;
	bf16_t* xs;
	uint32_t top_k;
	uint32_t num_rows;
	float eps;
};

template <uint32_t N, uint32_t kWorld, uint32_t kBlock, bool kNorm, bool kUsePDL, int kSplit>
__global__ __launch_bounds__(kBlock) void all_gather_rmsnorm_kernel(const __grid_constant__ Params params) {
	using namespace device;
	constexpr uint32_t kNLocal = N / kWorld;
	constexpr uint32_t kRowVecs = N / kVec;
	constexpr uint32_t kPacks = kRowVecs / kBlock;
	static_assert(kRowVecs % kBlock == 0, "every thread owns whole vectors of a row");
	static_assert(kNLocal % kVec == 0, "a vector must never cross a rank block");
	using BF16Vec = AlignedVector<bf16x2_t, kVec / 2>;
	__shared__ float smem[kBlock / 32];
	__shared__ alignas(16) bf16_t normed[kNorm ? N : kVec];
	__shared__ int32_t row_slot[32];

	const auto bx = blockIdx.x;
	const auto tx = threadIdx.x;
	PDLWaitPrimary<kUsePDL>();
	const uint32_t phase = params.counter[bx].get() & 1;
	const uint32_t half_off = phase * params.half_bytes;

	if (const auto num_blocks = gridDim.x; kSplit != 1 && bx == num_blocks - 1) {
		[[unlikely]];
		PDLTriggerSecondary<kUsePDL>();
		__syncthreads();
		for (uint32_t i = num_blocks - 1 + tx; i < params.num_counters; i += kBlock)
			params.counter[i].set(phase ^ 1);
		return;
	}

	const uint32_t num_work = gridDim.x - (kSplit != 1);
	const uint32_t local_vecs = kSplit == 2 ? 0 : params.num_rows * (kNLocal / kVec);
	const size_t push_off = half_off + size_t(params.rank) * params.num_rows * kNLocal * sizeof(bf16_t);
	const bool deal = local_vecs <= 8 * kBlock;
	for (uint32_t v = deal ? ((tx / 32) * num_work + bx) * 32 + tx % 32 : bx * kBlock + tx; v < local_vecs;
			 v += num_work * kBlock) {
		uint4 raw = reinterpret_cast<const uint4*>(params.local)[v];
		uint32_t* w = reinterpret_cast<uint32_t*>(&raw);
#pragma unroll
		for (uint32_t j = 0; j < 4; ++j) {
			if ((w[j] & 0xffffu) == 0) w[j] |= 0x8000u;
			if ((w[j] >> 16) == 0) w[j] |= 0x80000000u;
		}
#pragma unroll
		for (uint32_t i = 0; i < kWorld; ++i) ptx::st_relaxed_16B(raw, params.ws[i] + push_off, v);
	}
	PDLTriggerSecondary<kUsePDL>();
	if (kSplit == 1) return;

	BF16Vec weight_v[kPacks];
	if constexpr (kNorm) {
#pragma unroll
		for (uint32_t p = 0; p < kPacks; ++p)
			weight_v[p].load(params.weight, tx + p * kBlock);
	}
	bf16_t* const ws = reinterpret_cast<bf16_t*>(params.ws_local + half_off);
	for (uint32_t row = bx; row < params.num_rows; row += num_work) {
		if (params.slot != nullptr && tx < params.top_k) row_slot[tx] = params.slot[row * params.top_k + tx];
		uint4 raw[kPacks];
		bf16_t* src[kPacks];
#pragma unroll
		for (uint32_t p = 0; p < kPacks; ++p) {
			const uint32_t col = (tx + p * kBlock) * kVec;
			src[p] = ws + (size_t(col / kNLocal) * params.num_rows + row) * kNLocal + col % kNLocal;
			ptx::ld_relaxed_16B(raw[p], src[p], 0);
		}
		float sum_sq = 0.0f;
#pragma unroll
		for (uint32_t p = 0; p < kPacks; ++p) {
			while (muse_ag_norm::vector_pending(raw[p]))
				ptx::ld_relaxed_16B(raw[p], src[p], 0);
			*reinterpret_cast<uint4*>(src[p]) = make_uint4(0, 0, 0, 0);
			if constexpr (!kNorm) {
				reinterpret_cast<uint4*>(params.out + size_t(row) * N)[tx + p * kBlock] = raw[p];
				continue;
			}
			const auto& x = *reinterpret_cast<const BF16Vec*>(&raw[p]);
#pragma unroll
			for (uint32_t q = 0; q < kVec / 2; ++q) {
				const auto v = cast<fp32x2_t>(x[q]);
				sum_sq = fmaf(v.x, v.x, sum_sq);
				sum_sq = fmaf(v.y, v.y, sum_sq);
			}
		}
		if constexpr (!kNorm) continue;
		sum_sq = cta::reduce_sum<kBlock>(sum_sq, smem);
		const float rstd = math::rsqrt(sum_sq / N + params.eps);
#pragma unroll
		for (uint32_t p = 0; p < kPacks; ++p) {
			const auto& x = *reinterpret_cast<const BF16Vec*>(&raw[p]);
			BF16Vec y;
#pragma unroll
			for (uint32_t q = 0; q < kVec / 2; ++q) {
				auto v = cast<fp32x2_t>(x[q]);
				const auto wf = cast<fp32x2_t>(weight_v[p][q]);
				v.x *= rstd;
				v.y *= rstd;
				v.x *= wf.x;
				v.y *= wf.y;
				y[q] = cast<bf16x2_t>(v);
			}
			if (params.slot == nullptr) y.store(params.out + size_t(row) * N, tx + p * kBlock);
			else y.store(normed, tx + p * kBlock);
		}
		if (params.slot != nullptr) {
			__syncthreads();
			const uint32_t* nw = reinterpret_cast<const uint32_t*>(normed);
			for (uint32_t d = tx; d < kRowVecs; d += kBlock) {
				const uint32_t s0 = ((d & ~7u) | (d >> 2 & 1)) * 4 + (d & 3);
				const uint4 o = make_uint4(nw[s0], nw[s0 + 8], nw[s0 + 16], nw[s0 + 24]);
				for (uint32_t k = 0; k < params.top_k; ++k) {
					if (const int32_t s = row_slot[k]; s >= 0) reinterpret_cast<uint4*>(params.xs + size_t(s) * N)[d] = o;
				}
			}
		}
		__syncthreads();
	}
	__syncthreads();
	if (tx == 0) params.counter[bx].set(phase ^ 1);
}

}

template <uint32_t N, uint32_t kWorld, uint32_t kBlock, bool kNorm, bool kUsePDL>
struct MuseSparkAllGatherRMSNorm {
	template <int kSplit>
	static constexpr auto kernel = muse_all_gather_rmsnorm::all_gather_rmsnorm_kernel<N, kWorld, kBlock, kNorm, kUsePDL, kSplit>;

	static void run(CommunicatorRef ref, TensorView local, Optional<TensorView> weight, TensorView out, double eps,
									Optional<TensorView> slot, Optional<TensorView> xs, int64_t split) {
		using namespace host;
		const auto& push = ref.get()->get_push_obj();

		auto M = SymbolicSize{"num_tokens"};
		auto K = SymbolicSize{"top_k"};
		auto device = SymbolicDevice{};
		device.set_options<kDLCUDA>();
		TensorMatcher({M, N / kWorld}).with_dtype<bf16_t>().with_device(device).verify(local);
		CHECK_HOST(weight.has_value() == kNorm) << "a norm weight is passed exactly with kNorm";
		if constexpr (kNorm) TensorMatcher({N}).with_dtype<bf16_t>().with_device(device).verify(weight.value());
		TensorMatcher({M, N}).with_dtype<bf16_t>().with_device(device).verify(out);
		CHECK_HOST(slot.has_value() == xs.has_value() && (kNorm || !xs.has_value()) && N % 64 == 0);
		if (xs.has_value()) {
			TensorMatcher({M, K, N}).with_dtype<bf16_t>().with_device(device).verify(xs.value());
			TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(slot.value());
			CHECK_HOST(slot.value().size(0) >= M.unwrap() * K.unwrap() && K.unwrap() <= 32);
		}
		const auto num_tokens = static_cast<uint32_t>(M.unwrap());
		CHECK_HOST(num_tokens >= 1);
		CHECK_HOST(push.world_size == kWorld) << "the kernel is compiled for TP" << kWorld;
		CHECK_HOST(int64_t(num_tokens) * N * 2 <= int64_t(push.slot_bytes) * kWorld)
				<< "gathered rows exceed the push phase half " << push.slot_bytes * kWorld;
		CHECK_HOST(push.num_blocks >= 2) << "gather needs a work block and a counter-update block";

		const muse_all_gather_rmsnorm::Params params{
				.ws_local = push.workspaces[push.rank],
				.ws = push.workspaces,
				.counter = push.counter,
				.num_counters = push.num_blocks,
				.half_bytes = static_cast<uint32_t>(push.slot_bytes * push.world_size),
				.rank = push.rank,
				.local = static_cast<const bf16_t*>(local.data_ptr()),
				.weight = kNorm ? static_cast<const bf16_t*>(weight.value().data_ptr()) : nullptr,
				.out = static_cast<bf16_t*>(out.data_ptr()),
				.slot = xs.has_value() ? static_cast<const int32_t*>(slot.value().data_ptr()) : nullptr,
				.xs = xs.has_value() ? static_cast<bf16_t*>(xs.value().data_ptr()) : nullptr,
				.top_k = xs.has_value() ? static_cast<uint32_t>(K.unwrap()) : 0u,
				.num_rows = num_tokens,
				.eps = static_cast<float>(eps),
		};
		const auto num_work_blocks = std::min<uint32_t>(num_tokens, push.num_blocks - 1);
		const auto fn = split == 1 ? kernel<1> : split == 2 ? kernel<2> : kernel<0>;
		LaunchKernel(num_work_blocks + (split != 1), kBlock, device.unwrap()).enable_pdl(kUsePDL)(fn, params);
	}
};

namespace device::muse_moe_finalize {

template <uint32_t kWorld>
struct ArParams {
	distributed::PushWorkSpace<kWorld> ws;
	uint32_t rank, num_counters;
};

template <int kN>
SGL_DEVICE float warp_sum_transposed(float (&v)[kN], const uint32_t lane) {
	static_assert(kN >= 1 && kN <= 32 && (kN & (kN - 1)) == 0, "a power of two up to the warp size");
#pragma unroll
	for (int n = kN, off = 16; n > 1; n /= 2, off /= 2) {
		const bool upper = lane & off;
#pragma unroll
		for (int i = 0; i < n / 2; ++i) {
			const float keep = upper ? v[i + n / 2] : v[i];
			const float send = upper ? v[i] : v[i + n / 2];
			v[i] = keep + __shfl_xor_sync(0xffffffffu, send, off);
		}
	}
	float s = v[0];
#pragma unroll
	for (int off = 16 / kN; off > 0; off /= 2) s += __shfl_xor_sync(0xffffffffu, s, off);
	return s;
}

SGL_DEVICE float2 bf16_pair(const uint4& u, int j) {
	return __bfloat1622float2(reinterpret_cast<const bf16x2_t*>(&u)[j]);
}

template <int kHidden, int kTopK, int kThreads, bool kWeightFirst, uint32_t kWorld, bool kTritonOrder>
__global__ __launch_bounds__(kThreads * (kTritonOrder ? 2 : 1)) void finalize_kernel(
		const bf16_t* x,
		const float* scores,
		const int32_t* slots,
		const bf16_t* __restrict__ weight,
		bf16_t* __restrict__ out,
		float eps,
		const __grid_constant__ ArParams<kWorld> ar) {
	constexpr int kElems = kHidden / kThreads;
	constexpr int kVecs = kElems / 8;
	constexpr int kWarps = kThreads / 32;
	constexpr int kTok = kTritonOrder ? 2 : 1;
	static_assert(kHidden % (kThreads * 8) == 0, "hidden must split into 16-byte vectors per thread");

	__shared__ float reds[kTok][kWarps][kTopK];
	__shared__ float rstds[kTok][kTopK];
	float(&red)[kWarps][kTopK] = reds[threadIdx.x / kThreads];
	const int tok = blockIdx.x * kTok + threadIdx.x / kThreads;
	const int tid = threadIdx.x % kThreads;
	const int lane = tid % 32;
	const int warp = tid / 32;

	float2 wf[kVecs][4];
#pragma unroll
	for (int v = 0; v < kVecs; ++v) {
		const uint4 raw = reinterpret_cast<const uint4*>(weight)[v * kThreads + tid];
#pragma unroll
		for (int j = 0; j < 4; ++j) wf[v][j] = bf16_pair(raw, j);
	}

	PDLWaitPrimary<true>();
	[[maybe_unused]] const uint32_t epoch = kWorld > 1 ? ar.ws.counter[blockIdx.x].get() : 0;

	bool live[kTopK];
	float s[kTopK];
#pragma unroll
	for (int k = 0; k < kTopK; ++k) {
		live[k] = slots[tok * kTopK + k] >= 0;
		s[k] = scores[tok * kTopK + k];
	}

	const auto x_row = [&](int k) {
		return reinterpret_cast<const uint4*>(x + (static_cast<int64_t>(tok) * kTopK + k) * kHidden);
	};
	uint4 xv[kTopK][kVecs];
#pragma unroll
	for (int k = 0; k < kTopK; ++k) {
#pragma unroll
		for (int v = 0; v < kVecs; ++v)
			xv[k][v] = live[k] ? x_row(k)[v * kThreads + tid] : make_uint4(0u, 0u, 0u, 0u);
	}

	float ss[kTopK];
#pragma unroll
	for (int k = 0; k < kTopK; ++k) {
		float acc = 0.0f, q[kElems / 2];
#pragma unroll
		for (int v = 0; v < kVecs; ++v) {
#pragma unroll
			for (int j = 0; j < 4; ++j) {
				const float2 f = bf16_pair(xv[k][v], j);
				const float y0 = kWeightFirst ? f.x * wf[v][j].x : f.x;
				const float y1 = kWeightFirst ? f.y * wf[v][j].y : f.y;
				acc = fmaf(y0, y0, acc);
				acc = fmaf(y1, y1, acc);
				q[v * 4 + j] = fmaf(y0, y0, y1 * y1);
			}
		}
#pragma unroll
		for (int h = 1; h < kElems / 2; h *= 2)
#pragma unroll
			for (int e = 0; e + h < kElems / 2; e += 2 * h) q[e] += q[e + h];
		ss[k] = kTritonOrder ? q[0] : acc;
	}
	{
		constexpr int kLanesPerSlot = 32 / kTopK;
		const float tot = warp_sum_transposed(ss, lane);
		if (lane % kLanesPerSlot == 0) red[warp][lane / kLanesPerSlot] = tot;
	}
	__syncthreads();

	if (warp == 0 && lane < kTopK) {
		float tot = 0.0f, r[kWarps];
#pragma unroll
		for (int w = 0; w < kWarps; ++w) {
			tot += red[w][lane];
			r[w] = red[w][lane];
		}
#pragma unroll
		for (int h = kWarps / 2; h > 0; h /= 2)
#pragma unroll
			for (int w = 0; w < h; ++w) r[w] += r[w + h];
		rstds[threadIdx.x / kThreads][lane] = rsqrtf((kTritonOrder ? r[0] : tot) / kHidden + eps);
	}
	__syncthreads();
	float rstd[kTopK];
#pragma unroll
	for (int k = 0; k < kTopK; ++k) rstd[k] = rstds[threadIdx.x / kThreads][k];

	uint4 part[kVecs];
#pragma unroll
	for (int v = 0; v < kVecs; ++v) {
		float acc[8] = {};
#pragma unroll
		for (int k = 0; k < kTopK; ++k) {
			if (!live[k]) continue;
			const uint4 xr = kTritonOrder ? x_row(k)[v * kThreads + tid] : xv[k][v];
#pragma unroll
			for (int j = 0; j < 4; ++j) {
				const float2 f = bf16_pair(xr, j);
				float y0 = kWeightFirst ? f.x * wf[v][j].x : f.x;
				float y1 = kWeightFirst ? f.y * wf[v][j].y : f.y;
				y0 *= rstd[k];
				y1 *= rstd[k];
				if constexpr (!kWeightFirst) {
					y0 *= wf[v][j].x;
					y1 *= wf[v][j].y;
				}
				acc[2 * j] = fmaf(y0, s[k], acc[2 * j]);
				acc[2 * j + 1] = fmaf(y1, s[k], acc[2 * j + 1]);
			}
		}
		uint4 packed;
		bf16x2_t* o2 = reinterpret_cast<bf16x2_t*>(&packed);
#pragma unroll
		for (int j = 0; j < 4; ++j) o2[j] = __floats2bfloat162_rn(acc[2 * j], acc[2 * j + 1]);
		if (kWorld == 1) reinterpret_cast<uint4*>(out + static_cast<int64_t>(tok) * kHidden)[v * kThreads + tid] = packed;
		part[v] = packed;
	}
	PDLTriggerSecondary<true>();
	if constexpr (kWorld > 1) {
		using V = AlignedVector<bf16x2_t, 4>;
		using L = distributed::LamportTrait<bf16_t, 8, /*kAtom=*/4>;
		const auto& ws = ar.ws;
		const uint32_t T = gridDim.x * kTok, half = (epoch & 1) * ws.slot_bytes * kWorld;
		const uint32_t rows = T / kWorld, own = tok / rows, n = rows * kHidden / 8, row = (tok % rows) * kHidden / 8 + tid;
		const uint32_t src = half + ar.rank * ws.slot_bytes;
		uint8_t* const mine = ws.workspaces[ar.rank] + half;
		V empty, sum, vec[kWorld];
		L::fill_pos_zero(empty.data());
#pragma unroll
		for (int v = 0; v < kVecs; ++v) {
			L::clear_pos_zero(&part[v]);
			ptx::st_relaxed_16B(part[v], ws.workspaces[own] + src, row + v * kThreads);
		}
		for (uint32_t v = (blockIdx.x + gridDim.x * (threadIdx.x / 32)) * 32 + lane; v < n; v += gridDim.x * blockDim.x) {
			for (bool wait = true; wait;) {
				wait = false;
#pragma unroll
				for (uint32_t i = 0; i < kWorld; ++i) {
					ptx::ld_relaxed_16B(vec[i], mine + i * ws.slot_bytes, v);
					wait |= L::has_pos_zero(vec[i].data());
				}
			}
			sum = reduce_vec(vec);
			L::clear_pos_zero(sum.data());
#pragma unroll
			for (uint32_t i = 0; i < kWorld; ++i) {
				ptx::st_global_16B(empty, mine + i * ws.slot_bytes, v);
				ptx::st_relaxed_16B(sum, ws.workspaces[i] + src, n + v);
			}
		}
		V got[kVecs];
		bool ready[kVecs] = {};
		for (bool wait = true; wait;) {
			wait = false;
#pragma unroll
			for (int v = 0; v < kVecs; ++v) {
				if (ready[v]) continue;
				ptx::ld_relaxed_16B(got[v], mine + own * ws.slot_bytes, n + row + v * kThreads);
				ready[v] = !L::has_pos_zero(got[v].data());
				wait |= !ready[v];
			}
		}
#pragma unroll
		for (int v = 0; v < kVecs; ++v) {
			ptx::st_global_16B(got[v], out, tok * kHidden / 8 + v * kThreads + tid);
			ptx::st_global_16B(empty, mine + own * ws.slot_bytes, n + row + v * kThreads);
		}
		__syncthreads();
		if (threadIdx.x == 0) ws.counter[blockIdx.x].set(epoch ^ 1);
		for (uint32_t i = gridDim.x + threadIdx.x; blockIdx.x == 0 && i < ar.num_counters; i += blockDim.x)
			ws.counter[i].set(epoch ^ 1);
	}
}

}

template <int kHidden, int kTopK, int kThreads, bool kWeightFirst, uint32_t kWorld>
struct MuseMoeFinalize {
	template <bool kTritonOrder>
	static constexpr auto kernel =
			device::muse_moe_finalize::finalize_kernel<kHidden, kTopK, kThreads, kWeightFirst, kWorld, kTritonOrder>;

	static void
	run(Optional<CommunicatorRef> comm,
			TensorView x,
			TensorView scores,
			TensorView slots,
			TensorView weight,
			TensorView out,
			double eps) {
		using namespace host;
		auto T = SymbolicSize{"num_tokens"};
		auto device = SymbolicDevice{};
		device.set_options<kDLCUDA>();
		TensorMatcher({T, kTopK, kHidden}).with_dtype<bf16_t>().with_device(device).verify(x);
		TensorMatcher({T, kTopK}).with_dtype<fp32_t>().with_device(device).verify(scores);
		TensorMatcher({T, kTopK}).with_dtype<int32_t>().with_device(device).verify(slots);
		TensorMatcher({kHidden}).with_dtype<bf16_t>().with_device(device).verify(weight);
		TensorMatcher({T, kHidden}).with_dtype<bf16_t>().with_device(device).verify(out);
		const int64_t num_tokens = T.unwrap();
		device::muse_moe_finalize::ArParams<kWorld> ar{};
		if (comm.has_value()) {
			const auto& push = comm.value().get()->get_push_obj();
			RuntimeCheck(push.world_size == kWorld && num_tokens <= (2 - num_tokens % 2) * push.num_blocks && num_tokens % kWorld == 0);
			ar = {push.get_workspace<kWorld>(4 * num_tokens / kWorld * kHidden), push.rank, push.num_blocks};
		}
		const int64_t tok = kWorld > 1 && num_tokens > ar.num_counters ? 2 : 1;
		LaunchKernel(static_cast<uint32_t>(num_tokens / tok), static_cast<uint32_t>(kThreads * tok), device.unwrap())
				.enable_pdl()(
						tok > 1 ? kernel<true> : kernel<false>,
						static_cast<const bf16_t*>(x.data_ptr()),
						static_cast<const float*>(scores.data_ptr()),
						static_cast<const int32_t*>(slots.data_ptr()),
						static_cast<const bf16_t*>(weight.data_ptr()),
						static_cast<bf16_t*>(out.data_ptr()),
						static_cast<float>(eps),
						ar);
	}
};

}
